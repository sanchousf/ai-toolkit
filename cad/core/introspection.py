"""
Introspection, Schema Discovery, and Scene Template Generation Engine.
Provides machine-readable schemas, primitive specifications, parameter contracts,
and canonical scene generation for black-box operation.
"""

from __future__ import annotations
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Union


# ==============================================================================
# 1. Primitive Models Specification Catalog
# ==============================================================================

PRIMITIVES_SCHEMA: Dict[str, Dict[str, Any]] = {
    "BoxModel": {
        "class": "BoxModel",
        "category": "3D Primitive",
        "description": "Solid rectangular cuboid defined by length (X), width (Y), and height (Z).",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "center",
        "parameters": {
            "length": {"type": "float", "default": 10.0, "min": 0.001, "description": "Size along X axis in mm"},
            "width": {"type": "float", "default": 10.0, "min": 0.001, "description": "Size along Y axis in mm"},
            "height": {"type": "float", "default": 10.0, "min": 0.001, "description": "Size along Z axis in mm"},
            "fillet_radius": {"type": "float", "default": 0.0, "min": 0.0, "description": "Optional corner rounding radius in mm"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [64, 150, 240, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Box", "description": "Object identifier name"},
        },
    },
    "RoundedBoxModel": {
        "class": "RoundedBoxModel",
        "category": "3D Primitive",
        "description": "Solid rectangular cuboid with rounded vertical corners in XY.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "ground",
        "parameters": {
            "length": {"type": "float", "default": 50.0, "min": 0.001, "description": "Size along X axis in mm"},
            "width": {"type": "float", "default": 35.0, "min": 0.001, "description": "Size along Y axis in mm"},
            "height": {"type": "float", "default": 25.0, "min": 0.001, "description": "Size along Z axis in mm"},
            "radius": {"type": "float", "default": 5.0, "min": 0.0, "description": "Corner rounding radius in mm"},
            "segments": {"type": "int", "default": 12, "min": 2, "description": "Segments per rounded corner"},
            "origin_mode": {"type": "str", "default": "ground", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [64, 150, 240, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "RoundedBox", "description": "Object identifier name"},
        },
    },
    "SphereModel": {
        "class": "SphereModel",
        "category": "3D Primitive",
        "description": "Symmetrical 3D sphere defined by radius and tessellation resolution.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "center",
        "parameters": {
            "radius": {"type": "float", "default": 10.0, "min": 0.001, "description": "Radius of sphere in mm"},
            "subdivisions": {"type": "int", "default": 18, "min": 4, "max": 128, "description": "Radial tessellation ring count"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [230, 80, 80, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Sphere", "description": "Object identifier name"},
        },
    },
    "CylinderModel": {
        "class": "CylinderModel",
        "category": "3D Primitive",
        "description": "Right circular cylinder oriented along the Z axis.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "center",
        "parameters": {
            "radius": {"type": "float", "default": 5.0, "min": 0.001, "description": "Base circular radius in mm"},
            "height": {"type": "float", "default": 20.0, "min": 0.001, "description": "Length along Z axis in mm"},
            "segments": {"type": "int", "default": 32, "min": 6, "max": 256, "description": "Radial circumferential face segments"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [80, 200, 120, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Cylinder", "description": "Object identifier name"},
        },
    },
    "CapsuleModel": {
        "class": "CapsuleModel",
        "category": "3D Primitive",
        "description": "Elongated cylinder capped by hemispherical ends along the Z axis.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "center",
        "parameters": {
            "radius": {"type": "float", "default": 5.0, "min": 0.001, "description": "Hemisphere and cylinder radius in mm"},
            "height": {"type": "float", "default": 20.0, "min": 0.001, "description": "Total length including end caps in mm"},
            "segments": {"type": "int", "default": 24, "min": 8, "description": "Circumferential angular segments"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [180, 120, 220, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Capsule", "description": "Object identifier name"},
        },
    },
    "ConeModel": {
        "class": "ConeModel",
        "category": "3D Primitive",
        "description": "Truncated cone (frustum) or sharp cone defined by bottom and top radii.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "center",
        "parameters": {
            "radius_bottom": {"type": "float", "default": 10.0, "min": 0.0, "description": "Base radius in mm"},
            "radius_top": {"type": "float", "default": 0.0, "min": 0.0, "description": "Top radius in mm (0 for sharp apex)"},
            "height": {"type": "float", "default": 20.0, "min": 0.001, "description": "Height along Z axis in mm"},
            "segments": {"type": "int", "default": 32, "min": 6, "description": "Radial face segments"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [250, 180, 50, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Cone", "description": "Object identifier name"},
        },
    },
    "TorusModel": {
        "class": "TorusModel",
        "category": "3D Primitive",
        "description": "Doughnut-shaped ring primitive revolving a circular cross-section around the Z axis.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "center",
        "parameters": {
            "major_radius": {"type": "float", "default": 15.0, "min": 0.001, "description": "Distance from origin to cross-section center"},
            "minor_radius": {"type": "float", "default": 4.0, "min": 0.001, "description": "Radius of circular tube section"},
            "major_segments": {"type": "int", "default": 32, "min": 8, "description": "Tessellation around major ring"},
            "minor_segments": {"type": "int", "default": 16, "min": 6, "description": "Tessellation around tube ring"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [255, 105, 180, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Torus", "description": "Object identifier name"},
        },
    },
    "WedgeModel": {
        "class": "WedgeModel",
        "category": "3D Primitive",
        "description": "Right-triangular prism wedge tapering along X or Y axis.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "center",
        "parameters": {
            "length": {"type": "float", "default": 20.0, "min": 0.001, "description": "Base length along X in mm"},
            "width": {"type": "float", "default": 15.0, "min": 0.001, "description": "Width along Y in mm"},
            "height": {"type": "float", "default": 10.0, "min": 0.001, "description": "Height along Z in mm"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [100, 180, 240, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Wedge", "description": "Object identifier name"},
        },
    },
    "RegularPrismModel": {
        "class": "RegularPrismModel",
        "category": "3D Primitive",
        "description": "Regular N-sided polygon prism extruded along the Z axis (hexagons, octagons, etc.).",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "center",
        "parameters": {
            "sides": {"type": "int", "default": 6, "min": 3, "max": 64, "description": "Number of polygon vertices/sides"},
            "radius": {"type": "float", "default": 10.0, "min": 0.001, "description": "Radius of inscribed/circumscribed circle"},
            "height": {"type": "float", "default": 20.0, "min": 0.001, "description": "Prism extrusion height in mm"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [140, 200, 100, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Prism", "description": "Object identifier name"},
        },
    },
    "TextModel": {
        "class": "TextModel",
        "category": "3D Primitive",
        "description": "TrueType/OpenType font glyphs converted into solid 3D extruded geometry.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "center",
        "parameters": {
            "text": {"type": "str", "default": "CAD", "description": "String characters to render as solid geometry"},
            "font_size": {"type": "float", "default": 14.0, "min": 1.0, "description": "Glyph baseline height in mm"},
            "depth": {"type": "float", "default": 3.0, "min": 0.1, "description": "Extrusion depth thickness in mm"},
            "font_path": {"type": "str", "default": None, "description": "Optional direct path to .ttf or .otf font file"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [240, 240, 240, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Text", "description": "Object identifier name"},
        },
    },
    "PolylineModel": {
        "class": "PolylineModel",
        "category": "3D Primitive",
        "description": "3D curve or trajectory swept with a circular cross-section pipe/wire profile.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "center",
        "parameters": {
            "points": {"type": "list[list[float]]", "description": "Array of 3D coordinates defining polyline path"},
            "radius": {"type": "float", "default": 2.0, "min": 0.01, "description": "Swept tube radius in mm"},
            "closed": {"type": "bool", "default": False, "description": "Whether start and end vertices connect"},
            "caps": {"type": "str", "default": "round", "allowed": ["round", "flat", "none"], "description": "End cap style"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [80, 160, 240, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Polyline", "description": "Object identifier name"},
        },
    },
    "HeightfieldModel": {
        "class": "HeightfieldModel",
        "category": "3D Primitive",
        "description": "Closed watertight Cartesian or Polar heightfield solid with stitched walls and flat or custom bottom.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "ground",
        "parameters": {
            "height_fn": {"type": "callable", "default": None, "description": "Vectorized callable (x, y) -> z_top in mm"},
            "mode": {"type": "str", "default": "cartesian", "allowed": ["cartesian", "polar"], "description": "Grid topology mode"},
            "length": {"type": "float", "default": 80.0, "min": 0.001, "description": "X span in mm (cartesian mode)"},
            "width": {"type": "float", "default": 80.0, "min": 0.001, "description": "Y span in mm (cartesian mode)"},
            "radius": {"type": "float", "default": 50.0, "min": 0.001, "description": "Outer radius in mm (polar mode)"},
            "inner_radius": {"type": "float", "default": 0.0, "min": 0.0, "description": "Optional inner hole radius in mm (polar annulus)"},
            "base_height": {"type": "float", "default": 10.0, "min": 0.001, "description": "Default top height in mm when height_fn is None"},
            "min_thickness": {"type": "float", "default": 0.5, "min": 0.001, "description": "Minimum solid thickness clamp in mm"},
            "origin_mode": {"type": "str", "default": "ground", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [145, 140, 132, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Heightfield", "description": "Object identifier name"},
        },
    },
    "TerrainModel": {
        "class": "TerrainModel",
        "category": "3D Preset",
        "description": "Closed polar or Cartesian terrain solid driven by any NoiseGenerator (Perlin, Simplex, Voronoi, FBM, CompositeNoise).",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "ground",
        "parameters": {
            "noise": {"type": "NoiseGenerator", "default": None, "description": "Any NoiseGenerator or callable (x, y) -> z; defaults to 4-octave FBMNoise"},
            "mode": {"type": "str", "default": "polar", "allowed": ["polar", "cartesian"], "description": "Circular deck or rectangular tile"},
            "radius": {"type": "float", "default": 60.0, "min": 0.001, "description": "Outer radius in mm (polar mode)"},
            "height": {"type": "float", "default": 14.0, "min": 0.001, "description": "Base slab thickness in mm"},
            "noise_amplitude": {"type": "float", "default": 1.0, "description": "Multiplier applied to noise output in mm"},
            "crater_depth": {"type": "float", "default": 0.0, "description": "Optional central impact crater depth in mm"},
            "crater_radius": {"type": "float", "default": 0.0, "min": 0.0, "description": "Optional central impact crater radius in mm"},
            "edge_falloff": {"type": "float", "default": 0.0, "min": 0.0, "description": "Optional smooth rim fade-out distance in mm"},
            "seed": {"type": "int", "default": 42, "description": "Deterministic random seed for default FBMNoise"},
            "origin_mode": {"type": "str", "default": "ground", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [140, 136, 130, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Terrain", "description": "Object identifier name"},
        },
    },
    "RockModel": {
        "class": "RockModel",
        "category": "3D Preset",
        "description": "Faceted planar-cleavage rock or stone shard primitive generated via exact half-space intersection.",
        "units": "mm",
        "origin_modes": ["center", "ground"],
        "default_origin_mode": "ground",
        "parameters": {
            "size": {"type": "tuple[float,float,float]", "default": [30.0, 22.0, 20.0], "description": "Target (sx, sy, sz) bounding extents in mm"},
            "num_planes": {"type": "int", "default": 18, "min": 6, "description": "Number of cleavage planes"},
            "angularity": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "description": "Cleavage facet irregularity (0..1)"},
            "flat_bottom": {"type": "bool", "default": True, "description": "Clip bottom flat for flush bed/base placement"},
            "taper_top": {"type": "float", "default": 0.0, "min": 0.0, "max": 0.85, "description": "Upward taper for jagged shard/spire shapes"},
            "seed": {"type": "int", "default": 42, "description": "Deterministic random seed"},
            "origin_mode": {"type": "str", "default": "ground", "allowed": ["center", "ground"], "description": "Placement origin"},
            "color": {"type": "tuple[int,int,int,int]", "default": [128, 122, 115, 255], "description": "RGBA color tuple (0-255)"},
            "name": {"type": "str", "default": "Rock", "description": "Object identifier name"},
        },
    },
}


# ==============================================================================
# 2. Operations & Feature Synthesis Catalog
# ==============================================================================

OPERATIONS_SCHEMA: Dict[str, Dict[str, Any]] = {
    "CSG_Difference": {
        "name": "difference / cut",
        "method": "mesh_a.cut(mesh_b, blend_radius=0.0)",
        "category": "Constructive Solid Geometry (CSG)",
        "description": "Exact solid subtraction removing mesh_b volume from mesh_a.",
        "parameters": {
            "other": {"type": "MeshObject", "required": True, "description": "Tool mesh being subtracted"},
            "blend_radius": {"type": "float", "default": 0.0, "min": 0.0, "description": "Smooth fillet blending radius at junction"},
        },
    },
    "CSG_Union": {
        "name": "union / join",
        "method": "mesh_a.union(mesh_b, blend_radius=0.0)",
        "category": "Constructive Solid Geometry (CSG)",
        "description": "Exact solid merger fusing mesh_a and mesh_b into a single watertight manifold.",
        "parameters": {
            "other": {"type": "MeshObject", "required": True, "description": "Mesh being fused into receiver"},
            "blend_radius": {"type": "float", "default": 0.0, "min": 0.0, "description": "Smooth fillet blending radius at junction"},
        },
    },
    "CSG_Intersection": {
        "name": "intersection / intersect",
        "method": "mesh_a.intersect(mesh_b, blend_radius=0.0)",
        "category": "Constructive Solid Geometry (CSG)",
        "description": "Retains only the shared overlapping solid volume between mesh_a and mesh_b.",
        "parameters": {
            "other": {"type": "MeshObject", "required": True, "description": "Mesh being intersected"},
            "blend_radius": {"type": "float", "default": 0.0, "min": 0.0, "description": "Smooth blending radius at junction"},
        },
    },
    "ExtrusionModel": {
        "name": "ExtrusionModel",
        "category": "2D Sketch to 3D",
        "description": "Extrudes a planar Sketch2D polygon profile into a solid 3D body.",
        "parameters": {
            "sketch": {"type": "Sketch2D", "required": True, "description": "2D sketch with outer perimeter and optional holes"},
            "height": {"type": "float", "default": 10.0, "min": 0.001, "description": "Extrusion height distance in mm"},
            "taper_angle": {"type": "float", "default": 0.0, "description": "Draft/taper angle along extrusion vector in degrees"},
            "origin_mode": {"type": "str", "default": "center", "allowed": ["center", "ground"]},
        },
    },
    "RevolveModel": {
        "name": "RevolveModel",
        "category": "2D Sketch to 3D",
        "description": "Revolves a 2D cross-section profile around a coordinate axis.",
        "parameters": {
            "sketch": {"type": "Sketch2D", "required": True, "description": "Cross-section sketch profile"},
            "angle_degrees": {"type": "float", "default": 360.0, "min": 1.0, "max": 360.0, "description": "Sweep revolution angle"},
            "axis": {"type": "str", "default": "Z", "allowed": ["X", "Y", "Z"], "description": "Axis of revolution"},
        },
    },
    "LoftModel": {
        "name": "LoftModel",
        "category": "Advanced Modeling",
        "description": "Generates a transition solid bridging multiple cross-section sketches at spaced heights.",
        "parameters": {
            "sketches": {"type": "list[Sketch2D]", "required": True, "description": "Ordered sequence of 2D profile sketches"},
            "heights": {"type": "list[float]", "required": True, "description": "Z-offset positions for corresponding sketch profiles"},
            "closed": {"type": "bool", "default": False, "description": "Connect final sketch back to start sketch"},
        },
    },
    "Assembly": {
        "name": "Assembly / CADAssembly",
        "category": "Kinematics & Multi-Part",
        "description": "Solves multi-part mechanical mate constraints and supports animated exploded views.",
        "methods": {
            "add_part": "Register CADPart with geometry, fixed anchor status, and initial position.",
            "add_constraint": "Add Coincident, Concentric, Distance, or Parallel mate constraint.",
            "solve": "Execute constraint solver to compute part transformation matrices.",
            "set_exploded_ratio": "Interpolate assembly parts along mate vectors (0.0=assembled, 1.0=exploded).",
        },
    },
    "SDFModel": {
        "name": "SDFModel / SDFGroup",
        "category": "Organic & Smooth CSG",
        "description": "Signed Distance Fields evaluating mathematical distance functions with organic polynomial CSG blending.",
        "operations": ["smooth_union", "smooth_difference", "smooth_intersection", "chamfer_union"],
        "parameters": {
            "k": {"type": "float", "default": 3.0, "description": "Polynomial smoothing radius blending boundary intersections"},
        },
    },
    "SweepModel": {
        "name": "SweepModel",
        "category": "Advanced Modeling",
        "description": "Sweeps a planar 2D profile sketch along an arbitrary 3D trajectory path curve.",
        "parameters": {
            "sketch": {"type": "Sketch2D", "required": True, "description": "2D sketch cross-section profile"},
            "path": {"type": "list[list[float]]", "required": True, "description": "3D polyline path points [X, Y, Z]"},
        },
    },
    "simplify_mesh": {
        "name": "simplify_mesh / MeshSimplifier",
        "category": "Mesh Decimation & Optimization",
        "description": "Reduces triangle and vertex counts while preserving geometry silhouette using VTK or custom algorithms.",
        "parameters": {
            "model": {"type": "MeshObject", "required": True, "description": "Input 3D mesh model"},
            "target_reduction": {"type": "float", "default": 0.5, "min": 0.01, "max": 0.99, "description": "Target fraction of faces to decimate"},
            "backend": {"type": "str", "default": "auto", "allowed": ["auto", "pyvista", "custom"], "description": "Simplification algorithm backend"},
        },
    },
    "FileModel": {
        "name": "FileModel / FileObject",
        "category": "File Loading & Asset Import",
        "description": "Polymorphically loads 3D meshes (STL, OBJ, PLY, GLB, 3MF, BLEND) or Python CAD scenes (.py) into a scene with full spatial transformations and SDF support.",
        "parameters": {
            "file_path": {"type": "str | Path", "required": True, "description": "Target file path on disk (relative or absolute)"},
            "position": {"type": "tuple[float,float,float]", "default": [0.0, 0.0, 0.0], "description": "Placement position [X, Y, Z] in mm"},
            "rotation": {"type": "tuple | ndarray", "default": None, "description": "Orientation (Euler angles, quaternion, or 3x3 matrix)"},
            "scale": {"type": "float | tuple", "default": 1.0, "description": "Uniform or axis-specific scale factor [SX, SY, SZ]"},
            "color": {"type": "tuple[int,int,int,int]", "default": [64, 150, 240, 255], "description": "RGBA color tuple"},
            "visible": {"type": "bool", "default": True, "description": "Whether object is visible in rendering"},
            "name": {"type": "str", "default": None, "description": "Optional object name"},
        },
    },
    "MeshFileModel": {
        "name": "MeshFileModel",
        "category": "File Loading & Asset Import",
        "description": "Loads a 3D mesh geometry file (STL, OBJ, PLY, GLB, 3MF, BLEND) with exact triangle distance and watertight SDF sign evaluation.",
        "parameters": {
            "file_path": {"type": "str | Path", "required": True, "description": "Target 3D file path"},
            "position": {"type": "tuple[float,float,float]", "default": [0.0, 0.0, 0.0], "description": "Placement position [X, Y, Z] in mm"},
            "rotation": {"type": "tuple | ndarray", "default": None, "description": "Orientation"},
            "scale": {"type": "float | tuple", "default": 1.0, "description": "Scale factor"},
            "color": {"type": "tuple[int,int,int,int]", "default": None, "description": "RGBA color tuple"},
            "is_watertight": {"type": "bool", "default": None, "description": "Optional watertightness override for SDF"},
        },
    },
    "SceneFileModel": {
        "name": "SceneFileModel / SceneModel",
        "category": "File Loading & Asset Import",
        "description": "Loads an external Python CAD scene script (.py), preserving all objects, group hierarchy, parameter control, and SDF fields.",
        "parameters": {
            "file_path": {"type": "str | Path", "required": True, "description": "Python scene script path (.py)"},
            "position": {"type": "tuple[float,float,float]", "default": [0.0, 0.0, 0.0], "description": "Placement position [X, Y, Z] in mm"},
            "rotation": {"type": "tuple | ndarray", "default": None, "description": "Orientation"},
            "scale": {"type": "float | tuple", "default": 1.0, "description": "Scale factor"},
            "scene_params": {"type": "dict", "default": None, "description": "Optional parameters to configure loaded scene"},
        },
    },
}


# ==============================================================================
# 3. Public Schema Accessors
# ==============================================================================

def get_primitives_schema() -> Dict[str, Dict[str, Any]]:
    """Return the complete dictionary of primitive CAD models and parameter specifications."""
    return PRIMITIVES_SCHEMA


def get_operations_schema() -> Dict[str, Dict[str, Any]]:
    """Return the complete dictionary of CAD modeling operations and CSG specifications."""
    import copy
    from .common.capabilities import is_remesh_installed, is_brep_installed

    remesh_ok = is_remesh_installed()
    brep_ok = is_brep_installed()

    schema = copy.deepcopy(OPERATIONS_SCHEMA)
    if not remesh_ok:
        if "simplify_mesh" in schema and "parameters" in schema["simplify_mesh"]:
            p = schema["simplify_mesh"]["parameters"]
            if "backend" in p:
                p["backend"]["allowed"] = ["auto", "custom"]
                p["backend"]["default"] = "custom"

    if brep_ok:
        schema["BRepFillet"] = {
            "category": "brep",
            "description": "Exact OpenCascade rolling-ball fillet on all or selected BRepObject edges.",
            "parameters": {
                "radius": {"type": "float", "required": True, "description": "Fillet radius in mm"},
                "edges": {"type": "list[BRepEdge]", "default": None, "description": "Optional edge subset (None = all edges)"},
            },
        }
        schema["BRepChamfer"] = {
            "category": "brep",
            "description": "Exact OpenCascade symmetric chamfer on all or selected BRepObject edges.",
            "parameters": {
                "distance": {"type": "float", "required": True, "description": "Chamfer distance in mm"},
                "edges": {"type": "list[BRepEdge]", "default": None, "description": "Optional edge subset (None = all edges)"},
            },
        }
        schema["BRepBoolean"] = {
            "category": "brep",
            "description": "Exact OpenCascade B-rep boolean (Union, Difference, Intersection) via EvaluationPath.BREP or BRepObject.boolean_*.",
            "parameters": {
                "path": {"type": "EvaluationPath", "default": "brep", "description": "EvaluationPath.BREP"},
            },
        }
    return schema


def get_schema_for_type(type_name: str) -> Optional[Dict[str, Any]]:
    """
    Lookup schema and parameter contract by class name or keyword (case-insensitive).
    Examples: 'BoxModel', 'box', 'cylinder', 'ExtrusionModel', 'difference'.
    """
    key = type_name.strip().lower()

    if key in ("config", "workspace", "workspaceconfig", "cad.config", "cadconfig", ".cadrc"):
        from .config import WORKSPACE_CONFIG_SCHEMA
        res = dict(WORKSPACE_CONFIG_SCHEMA)
        res.setdefault("name", "CADWorkspaceConfig")
        return res

    # Search primitives
    for p_name, p_spec in PRIMITIVES_SCHEMA.items():
        if p_name.lower() == key or key in p_name.lower():
            res = dict(p_spec)
            res.setdefault("name", p_name)
            return res

    # Search operations
    for op_name, op_spec in OPERATIONS_SCHEMA.items():
        if op_name.lower() == key or key in op_name.lower():
            res = dict(op_spec)
            res.setdefault("name", op_name)
            return res

    return None


# ==============================================================================
# 4. Canonical Scene Template Generators
# ==============================================================================

TEMPLATES: Dict[str, str] = {
    "parametric": '''"""
Parametric CAD Scene Template.
Author: Generated by CAD Introspection Engine
"""

from __future__ import annotations
from cad.scene import BaseScene, BoxModel, CylinderModel, ObjectGroup, OriginMode
try:
    import dearpygui.dearpygui as dpg
except ImportError:
    dpg = None


class ParametricScene(BaseScene):
    name = "{scene_name}"

    def __init__(self):
        super().__init__()
        # Initial parameters
        self.length: float = 80.0
        self.width: float = 50.0
        self.height: float = 15.0
        self.hole_radius: float = 4.0

        # Construct initial model
        self.model = self.construct_model()

    def construct_model(self) -> ObjectGroup:
        """Construct the 3D model from current parameters."""
        # 1. Base Plate
        base = BoxModel(
            length=self.length,
            width=self.width,
            height=self.height,
            origin_mode=OriginMode.GROUND,
            color=(70, 130, 210, 255)
        )

        # 2. Subtract mounting holes
        cutter = CylinderModel(
            radius=self.hole_radius,
            height=self.height + 4.0,
            origin_mode=OriginMode.GROUND
        ).translate(z=-2.0)

        # Cut 4 corner holes
        dx = (self.length / 2.0) - 10.0
        dy = (self.width / 2.0) - 10.0
        for sx in (-1, 1):
            for sy in (-1, 1):
                hole = cutter.copy().translate(x=sx * dx, y=sy * dy)
                base = base.cut(hole)

        return ObjectGroup(self.name, [base])

    def setup_ui(self, parent_tag: str, on_change_callback: "Callable[[], None]") -> None:
        """Register interactive parameter controls in the CAD viewer GUI."""
        if dpg is None or not dpg.does_item_exist(parent_tag):
            return

        def _on_change(sender, val, user_data):
            setattr(self, user_data, float(val))
            self.model = self.construct_model()
            on_change_callback()

        dpg.add_slider_float(
            label="Length (X)",
            default_value=self.length,
            min_value=30.0,
            max_value=150.0,
            parent=parent_tag,
            user_data="length",
            callback=_on_change
        )
        dpg.add_slider_float(
            label="Width (Y)",
            default_value=self.width,
            min_value=20.0,
            max_value=120.0,
            parent=parent_tag,
            user_data="width",
            callback=_on_change
        )
        dpg.add_slider_float(
            label="Thickness (Z)",
            default_value=self.height,
            min_value=4.0,
            max_value=40.0,
            parent=parent_tag,
            user_data="height",
            callback=_on_change
        )
        dpg.add_slider_float(
            label="Hole Radius",
            default_value=self.hole_radius,
            min_value=2.0,
            max_value=10.0,
            parent=parent_tag,
            user_data="hole_radius",
            callback=_on_change
        )

    def get_model(self):
        return self.model


def create_scene() -> BaseScene:
    return ParametricScene()
''',

    "basic": '''"""
Basic CAD Scene Template.
Author: Generated by CAD Introspection Engine
"""

from __future__ import annotations
from cad.scene import BaseScene, BoxModel, CylinderModel, OriginMode


class BasicScene(BaseScene):
    name = "{scene_name}"

    def __init__(self):
        super().__init__()
        # Build base body
        body = BoxModel(
            length=60.0,
            width=40.0,
            height=25.0,
            origin_mode=OriginMode.GROUND,
            color=(80, 180, 240, 255)
        )
        # Subtract center bore
        bore = CylinderModel(
            radius=12.0,
            height=30.0,
            origin_mode=OriginMode.GROUND
        ).translate(z=-2.0)

        self.model = body.cut(bore)

    def get_model(self):
        return self.model


def create_scene() -> BaseScene:
    return BasicScene()
''',

    "assembly": '''"""
Kinematic CAD Assembly Scene Template.
Author: Generated by CAD Introspection Engine
"""

from __future__ import annotations
from cad.scene import (
    BaseScene,
    BoxModel,
    CylinderModel,
    CADPart,
    CADAssembly,
    OriginMode,
)


class AssemblyScene(BaseScene):
    name = "{scene_name}"

    def __init__(self):
        super().__init__()
        self.assembly = CADAssembly(name=self.name)

        # Base Mounting Frame
        frame_mesh = BoxModel(length=70.0, width=50.0, height=12.0, origin_mode=OriginMode.GROUND, color=(100, 110, 120, 255))
        self.part_frame = CADPart(name="Frame", base_object=frame_mesh, fixed=True)
        self.assembly.add_part(self.part_frame, grounded=True)

        # Shaft Pin
        pin_mesh = CylinderModel(radius=6.0, height=35.0, origin_mode=OriginMode.GROUND, color=(240, 180, 40, 255))
        self.part_pin = CADPart(name="Pin", base_object=pin_mesh, fixed=False)
        self.assembly.add_part(self.part_pin)

        # Solve mates
        self.assembly.solve()

    def get_model(self):
        return self.assembly


def create_scene() -> BaseScene:
    return AssemblyScene()
''',

    "sdf": '''"""
Organic Signed Distance Field (SDF) Scene Template.
Author: Generated by CAD Introspection Engine
"""

from __future__ import annotations
from cad.scene import BaseScene, BoxModel, SphereModel, SDFGroup, SDFOps, OriginMode


class OrganicSDFScene(BaseScene):
    name = "{scene_name}"

    def __init__(self):
        super().__init__()
        # 1. Base Core Cuboid
        box = BoxModel(length=40.0, width=40.0, height=40.0, origin_mode=OriginMode.CENTER)
        # 2. Smooth subtract intersecting sphere
        sphere = SphereModel(radius=26.0, origin_mode=OriginMode.CENTER)

        # 3. Create CSG group
        self.group = SDFGroup(
            name=self.name,
            objects=[box, sphere],
            op=SDFOps.DIFFERENCE,
            resolution=24,
            origin_mode=OriginMode.CENTER,
        )
        self.group.construct_mesh()

    def get_model(self):
        return self.group


def create_scene() -> BaseScene:
    return OrganicSDFScene()
''',

    "sketch": '''"""
2D Sketch-to-3D Extrusion CAD Scene Template.
Author: Generated by CAD Introspection Engine
"""

from __future__ import annotations
from cad.scene import BaseScene, Sketch2D, ExtrusionModel, OriginMode


class SketchExtrusionScene(BaseScene):
    name = "{scene_name}"

    def __init__(self):
        super().__init__()
        # 1. Draw 2D profile on XY workplane
        sketch = Sketch2D.rounded_rectangle(width=70.0, height=45.0, corner_radius=6.0)

        # 2. Subtract mounting holes in 2D
        hole1 = Sketch2D.circle(radius=3.5, center=(-22.0, -10.0))
        hole2 = Sketch2D.circle(radius=3.5, center=(22.0, -10.0))
        hole3 = Sketch2D.circle(radius=4.5, center=(0.0, 10.0))
        sketch = sketch.cut(hole1).cut(hole2).cut(hole3)

        # 3. Extrude 2D sketch into 3D solid
        self.model = ExtrusionModel(
            sketch=sketch,
            height=10.0,
            origin_mode=OriginMode.GROUND,
            color=(75, 170, 220, 255)
        )

    def get_model(self):
        return self.model


def create_scene() -> BaseScene:
    return SketchExtrusionScene()
''',
}


def generate_scene_template(template_type: str = "parametric", scene_name: Optional[str] = None) -> str:
    """
    Generate canonical, guaranteed-working Python source code for a CAD scene.
    Supported types: 'parametric', 'basic', 'assembly', 'sdf', 'sketch'.
    """
    ttype = template_type.strip().lower()
    if ttype not in TEMPLATES:
        allowed = ", ".join(sorted(TEMPLATES.keys()))
        raise ValueError(f"Unknown template type '{template_type}'. Allowed types: {allowed}")

    disp_name = scene_name or f"{ttype.capitalize()} CAD Scene"
    return TEMPLATES[ttype].format(scene_name=disp_name)


# ==============================================================================
# 5. CLI Handler
# ==============================================================================

def inspect_mesh_file(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Inspect a 3D mesh or 3MF assembly file without requiring optional lxml/rtree deps."""
    import zipfile
    import xml.etree.ElementTree as ET
    import numpy as np

    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".3mf":
        ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
        objects: List[Dict[str, Any]] = []
        build_items: List[Dict[str, Any]] = []
        with zipfile.ZipFile(path, "r") as z:
            for entry_name in z.namelist():
                if not entry_name.endswith(".model"):
                    continue
                root = ET.fromstring(z.read(entry_name))
                for obj in root.findall(".//m:object", ns):
                    mesh_el = obj.find("m:mesh", ns)
                    if mesh_el is None:
                        continue
                    verts = [
                        [float(v.attrib["x"]), float(v.attrib["y"]), float(v.attrib["z"])]
                        for v in mesh_el.findall(".//m:vertex", ns)
                    ]
                    tris = len(mesh_el.findall(".//m:triangle", ns))
                    arr = np.asarray(verts, dtype=np.float64) if verts else np.zeros((0, 3))
                    bmin = arr.min(axis=0).round(4).tolist() if len(arr) else [0.0, 0.0, 0.0]
                    bmax = arr.max(axis=0).round(4).tolist() if len(arr) else [0.0, 0.0, 0.0]
                    bext = (arr.max(axis=0) - arr.min(axis=0)).round(4).tolist() if len(arr) else [0.0, 0.0, 0.0]
                    objects.append({
                        "file": entry_name,
                        "id": obj.attrib.get("id"),
                        "name": obj.attrib.get("name"),
                        "vertices": len(verts),
                        "triangles": tris,
                        "bounds_min_mm": bmin,
                        "bounds_max_mm": bmax,
                        "extents_mm": bext,
                    })
                for item in root.findall(".//m:build/m:item", ns):
                    tf_str = item.attrib.get("transform", "")
                    tf_vals = [float(x) for x in tf_str.split()] if tf_str else []
                    pos = [round(tf_vals[9], 4), round(tf_vals[10], 4), round(tf_vals[11], 4)] if len(tf_vals) == 12 else [0.0, 0.0, 0.0]
                    build_items.append({
                        "objectid": item.attrib.get("objectid"),
                        "position_mm": pos,
                        "transform": tf_vals,
                    })
        return {
            "file": str(path),
            "format": "3mf",
            "objects": objects,
            "build_items": build_items,
        }

    if ext in (".fbx", ".fbx_ascii"):
        import trimesh
        from .io.fbx import load_fbx
        from .geometry.bone import Bone
        from .geometry.object_group import ObjectGroup

        loaded_cad = load_fbx(path)
        objects_info: List[Dict[str, Any]] = []
        bones_info: List[Dict[str, Any]] = []
        all_mins: List[np.ndarray] = []
        all_maxs: List[np.ndarray] = []
        total_verts = 0
        total_tris = 0

        def _walk_fbx(node: Any) -> None:
            nonlocal total_verts, total_tris
            if node is None:
                return
            if isinstance(node, Bone):
                M = np.asarray(node.world_transform_matrix, dtype=np.float64)
                head = M[:3, 3]
                tail = (M @ np.array([0.0, 0.0, float(node.length), 1.0], dtype=np.float64))[:3]
                parent_b = node.parent_bone
                bones_info.append({
                    "name": node.name,
                    "parent": parent_b.name if parent_b is not None else None,
                    "length_mm": round(float(node.length), 4),
                    "head_mm": [round(float(x), 4) for x in head],
                    "tail_mm": [round(float(x), 4) for x in tail],
                })
                for child in getattr(node, "children", []):
                    _walk_fbx(child)
                return

            if isinstance(node, ObjectGroup):
                for child in getattr(node, "children", []):
                    _walk_fbx(child)
                return

            verts = node.get_vertices()
            faces = node.get_faces()
            if len(verts) == 0 or len(faces) == 0:
                return

            total_verts += int(len(verts))
            total_tris += int(len(faces))
            bmin = verts.min(axis=0)
            bmax = verts.max(axis=0)
            all_mins.append(bmin)
            all_maxs.append(bmax)
            ext_mm = (bmax - bmin).round(4).tolist()
            center_mm = ((bmin + bmax) * 0.5).round(4).tolist()

            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            mat_list: List[Dict[str, Any]] = []
            for m_name, minfo in getattr(node, "material_groups", {}).items():
                v_idx = np.asarray(minfo.get("vertex_indices", ()), dtype=np.int64)
                valid_v = v_idx[(v_idx >= 0) & (v_idx < len(verts))]
                if len(valid_v) > 0:
                    m_pts = verts[valid_v]
                    m_min = m_pts.min(axis=0).round(4).tolist()
                    m_max = m_pts.max(axis=0).round(4).tolist()
                    m_ctr = m_pts.mean(axis=0).round(4).tolist()
                else:
                    m_min = m_max = m_ctr = [0.0, 0.0, 0.0]
                mat_list.append({
                    "name": m_name,
                    "material_index": int(minfo.get("material_index", 0)),
                    "color": list(minfo.get("color", [180, 180, 180, 255])),
                    "face_count": int(minfo.get("face_count", 0)),
                    "vertex_count": int(minfo.get("vertex_count", 0)),
                    "bounds_min_mm": m_min,
                    "bounds_max_mm": m_max,
                    "center_mm": m_ctr,
                })

            islands = node.get_islands_info()
            skin = getattr(node, "skin_binding", None)
            objects_info.append({
                "name": node.name,
                "vertices": int(len(verts)),
                "triangles": int(len(faces)),
                "is_watertight": bool(tm.is_watertight),
                "bounds_min_mm": bmin.round(4).tolist(),
                "bounds_max_mm": bmax.round(4).tolist(),
                "extents_mm": ext_mm,
                "center_mm": center_mm,
                "materials": mat_list,
                "island_count": len(islands),
                "islands": islands,
                "has_skin_binding": skin is not None,
                "skinned_bone_count": len(skin.bones) if skin is not None else 0,
            })

        _walk_fbx(loaded_cad)

        if all_mins:
            g_min = np.min(np.vstack(all_mins), axis=0)
            g_max = np.max(np.vstack(all_maxs), axis=0)
            g_ext = (g_max - g_min).round(4).tolist()
            g_ctr = ((g_min + g_max) * 0.5).round(4).tolist()
            g_min_l = g_min.round(4).tolist()
            g_max_l = g_max.round(4).tolist()
        else:
            g_min_l = g_max_l = g_ext = g_ctr = [0.0, 0.0, 0.0]

        return {
            "file": str(path),
            "format": "fbx",
            "vertices": total_verts,
            "triangles": total_tris,
            "bounds_min_mm": g_min_l,
            "bounds_max_mm": g_max_l,
            "extents_mm": g_ext,
            "center_mm": g_ctr,
            "objects": objects_info,
            "bones": bones_info,
        }

    import trimesh
    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        dumped = loaded.dump(concatenate=True)
        loaded = dumped if isinstance(dumped, trimesh.Trimesh) else trimesh.Trimesh()
    bmin = loaded.bounds[0].round(4).tolist()
    bmax = loaded.bounds[1].round(4).tolist()
    ext_mm = loaded.extents.round(4).tolist()
    center_mm = ((loaded.bounds[0] + loaded.bounds[1]) * 0.5).round(4).tolist()
    return {
        "file": str(path),
        "format": ext.lstrip("."),
        "vertices": int(len(loaded.vertices)),
        "triangles": int(len(loaded.faces)),
        "is_watertight": bool(loaded.is_watertight),
        "volume_mm3": round(float(loaded.volume), 4) if loaded.is_watertight else None,
        "bounds_min_mm": bmin,
        "bounds_max_mm": bmax,
        "extents_mm": ext_mm,
        "center_mm": center_mm,
    }


def run_introspection_cli(argv: Optional[List[str]] = None) -> int:
    """Entry point for 'cad info', 'cad schema', and 'cad new-scene' subcommands."""
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print("Usage: cad <info | schema | new-scene> [options]")
        return 1

    subcmd = argv[0].lower()
    sub_args = argv[1:]

    if subcmd == "info":
        parser = argparse.ArgumentParser(prog="cad info", description="Introspect CAD primitives, operations, and engine schemas.")
        parser.add_argument("--primitives", "-p", action="store_true", help="Dump all 3D primitives specifications")
        parser.add_argument("--operations", "-o", action="store_true", help="Dump all modeling and CSG operations")
        parser.add_argument("--capabilities", "-c", action="store_true", help="Dump installed optional capabilities (e.g. Blender, Remesh)")
        parser.add_argument("--mesh", "-m", type=str, default=None, help="Inspect a 3D mesh or 3MF file (bounds, extents, watertightness, 3MF parts)")
        parser.add_argument("--all", "-a", action="store_true", help="Dump full engine specifications")
        parser.add_argument("--json", action="store_true", help="Output machine-readable JSON format")
        parsed = parser.parse_args(sub_args)

        if parsed.mesh:
            try:
                mesh_info = inspect_mesh_file(parsed.mesh)
            except Exception as e:
                print(f"[ERROR] Failed to inspect mesh '{parsed.mesh}': {e}", file=sys.stderr)
                return 1
            if parsed.json:
                print(json.dumps(mesh_info, indent=2))
            else:
                print(f"=== Mesh Info: {mesh_info['file']} ({mesh_info['format'].upper()}) ===")
                if mesh_info["format"] == "3mf":
                    print(f"  Objects: {len(mesh_info['objects'])}, Build Items: {len(mesh_info['build_items'])}")
                    for obj in mesh_info["objects"]:
                        print(f"    * id={obj['id']} ({obj['file']}): verts={obj['vertices']}, tris={obj['triangles']}, extents={obj['extents_mm']}")
                elif mesh_info["format"] == "fbx":
                    print(
                        f"  Objects: {len(mesh_info['objects'])}, Bones: {len(mesh_info['bones'])}, "
                        f"Total Vertices: {mesh_info['vertices']}, Total Triangles: {mesh_info['triangles']}"
                    )
                    print(f"  Extents (mm): {mesh_info['extents_mm']}, Center (mm): {mesh_info['center_mm']}")
                    for obj in mesh_info["objects"]:
                        mat_names = [m["name"] for m in obj.get("materials", [])]
                        mat_str = f", materials={mat_names}" if mat_names else ""
                        print(
                            f"    * {obj['name']}: verts={obj['vertices']}, tris={obj['triangles']}, "
                            f"islands={obj['island_count']}, extents={obj['extents_mm']}{mat_str}"
                        )
                else:
                    print(f"  Vertices: {mesh_info['vertices']}, Triangles: {mesh_info['triangles']}, Watertight: {mesh_info['is_watertight']}")
                    print(f"  Extents (mm): {mesh_info['extents_mm']}, Center (mm): {mesh_info['center_mm']}")
                    print(f"  Bounds: {mesh_info['bounds_min_mm']} .. {mesh_info['bounds_max_mm']}")
            return 0

        # Default to dumping all if neither flag specified
        dump_all = parsed.all or (not parsed.primitives and not parsed.operations and not parsed.capabilities)
        data: Dict[str, Any] = {}
        if dump_all or parsed.primitives:
            data["primitives"] = get_primitives_schema()
        if dump_all or parsed.operations:
            data["operations"] = get_operations_schema()
        if dump_all or parsed.capabilities:
            from .common import get_installed_capabilities
            caps = get_installed_capabilities()
            if caps or parsed.capabilities:
                data["capabilities"] = caps

        if parsed.json:
            print(json.dumps(data, indent=2))
        else:
            print("=== CAD Engine Architecture & Introspection Schema ===\n")
            if "capabilities" in data:
                if data["capabilities"]:
                    print(f"[Installed Optional Capabilities] ({len(data['capabilities'])} active):")
                    for name, spec in data["capabilities"].items():
                        b_info = spec.get("backend") or "available"
                        ver_str = f" v{spec['version']}" if spec.get("version") else ""
                        print(f"  * {name.capitalize()}: {b_info}{ver_str} - {spec.get('description', '')}")
                else:
                    print("[Installed Optional Capabilities]: None (install with 'pip install -e .[all]')")
                print()
            if "primitives" in data:
                print(f"[3D Primitives] ({len(data['primitives'])} available):")
                for name, spec in data["primitives"].items():
                    print(f"  * {name}: {spec['description']}")
                    for p_name, p_info in spec["parameters"].items():
                        req = " (required)" if p_info.get("required") else f" [default: {p_info.get('default')}]"
                        print(f"      - {p_name} ({p_info.get('type')}){req}: {p_info.get('description', '')}")
                print()
            if "operations" in data:
                print(f"[Modeling & CSG Operations] ({len(data['operations'])} available):")
                for name, spec in data["operations"].items():
                    print(f"  * {name} ({spec['category']}): {spec['description']}")
                print()
        return 0

    elif subcmd == "schema":
        parser = argparse.ArgumentParser(prog="cad schema", description="Display signature and parameter contracts for a CAD entity.")
        parser.add_argument("name", type=str, help="Entity class name (e.g. BoxModel, CylinderModel, ExtrusionModel)")
        parser.add_argument("--json", action="store_true", help="Output machine-readable JSON format")
        parsed = parser.parse_args(sub_args)

        spec = get_schema_for_type(parsed.name)
        if spec is None:
            print(f"[ERROR] Entity '{parsed.name}' not found in engine schema catalog.", file=sys.stderr)
            print("Available primitives: " + ", ".join(PRIMITIVES_SCHEMA.keys()), file=sys.stderr)
            return 1

        if parsed.json:
            print(json.dumps(spec, indent=2))
        elif spec.get("name") == "CADWorkspaceConfig":
            print("=== Schema: CAD Workspace Configuration (.cadrc / cad.config.json / pyproject.toml) ===")
            print(f"Description: {spec.get('description', '')}\n")
            print("Properties:")
            for p_name, p_info in spec.get("properties", {}).items():
                p_type = p_info.get("type") or (
                    "/".join([t.get("type", "obj") for t in p_info.get("oneOf", [])])
                    if "oneOf" in p_info else "any"
                )
                p_def = f" [default: {p_info.get('default')}]" if "default" in p_info else ""
                print(f"  * {p_name} ({p_type}){p_def}:")
                if p_info.get("description"):
                    print(f"      {p_info.get('description')}")
        else:
            print(f"=== Schema: {parsed.name} ===")
            print(f"Description: {spec.get('description')}")
            print("Parameters:")
            for p_name, p_info in spec.get("parameters", {}).items():
                print(f"  * {p_name}: {p_info.get('type')} (default: {p_info.get('default')})")
                print(f"      {p_info.get('description', '')}")
        return 0

    elif subcmd in ("new-scene", "init-scene"):
        parser = argparse.ArgumentParser(prog="cad new-scene", description="Generate guaranteed-working scene templates.")
        parser.add_argument("--type", "-t", type=str, default="parametric", choices=list(TEMPLATES.keys()), help="Template type")
        parser.add_argument("--name", "-n", type=str, default=None, help="Display name for the scene")
        parser.add_argument("--output", "-o", type=str, default=None, help="Output destination file path")
        parsed = parser.parse_args(sub_args)

        code = generate_scene_template(template_type=parsed.type, scene_name=parsed.name)
        if parsed.output:
            out_path = Path(parsed.output).expanduser().resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(code, encoding="utf-8")
            print(f"[INFO] Created '{parsed.type}' scene template at: {out_path}")
        else:
            print(code)
        return 0

    else:
        print(f"[ERROR] Unknown subcommand '{subcmd}'. Expected 'info', 'schema', or 'new-scene'.", file=sys.stderr)
        return 1

