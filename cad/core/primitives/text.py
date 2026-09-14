"""
3D Text Object Module for CAD & 3D Printing.
Converts text strings into 3D polygonal meshes with exact 3D Signed Distance Fields (SDF)
via high-resolution 2D Euclidean Distance Transform (EDT) and 3D extrusion.
Uses matplotlib.font_manager for cross-platform system font discovery & resolution (Windows, macOS, Linux).
"""

from __future__ import annotations
import os
import sys
import math
from pathlib import Path
from typing import Tuple, Optional, Union, Callable, List, Dict
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, map_coordinates

try:
    from ..geometry.object import MeshObject
    from ..sdf.sdf_mesher import SDFMesher
except ImportError:
    from core.geometry.object import MeshObject
    from core.sdf.sdf_mesher import SDFMesher


# ==============================================================================
# Cross-Platform System Font Discovery (via matplotlib.font_manager)
# ==============================================================================

_FONT_CACHE: Optional[Dict[str, str]] = None


def get_system_font_directories() -> List[Path]:
    """Return all standard system and user font directories for Windows, macOS, and Linux."""
    dirs: List[Path] = []

    # Windows
    if sys.platform.startswith("win"):
        windir = os.environ.get("WINDIR", "C:\\Windows")
        dirs.append(Path(windir) / "Fonts")
        localapp = os.environ.get("LOCALAPPDATA")
        if localapp:
            dirs.append(Path(localapp) / "Microsoft" / "Windows" / "Fonts")

    # macOS
    elif sys.platform == "darwin":
        dirs.extend([
            Path("/System/Library/Fonts"),
            Path("/Library/Fonts"),
            Path("/System/Library/Fonts/Supplemental"),
            Path.home() / "Library" / "Fonts",
        ])

    # Linux & other Unix / BSD
    else:
        dirs.extend([
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            Path.home() / ".fonts",
            Path.home() / ".local" / "share" / "fonts",
        ])

    return [d for d in dirs if d.is_dir()]


def get_system_fonts_map() -> Dict[str, str]:
    """
    Scan and index all system fonts using matplotlib.font_manager (with filesystem fallback).
    Returns a sorted mapping of {HumanReadableFontName: FilePath}.
    Cached in memory for instant subsequent lookups.
    """
    global _FONT_CACHE
    if _FONT_CACHE is not None:
        return _FONT_CACHE

    fonts_map: Dict[str, str] = {}

    # 1. Primary Engine: matplotlib.font_manager
    try:
        import matplotlib.font_manager as fm
        for entry in fm.fontManager.ttflist:
            name = entry.name.strip()
            if not name or not os.path.isfile(entry.fname):
                continue
            is_regular = getattr(entry, "weight", "") in ("normal", "regular", 400) and getattr(entry, "style", "") == "normal"
            if name not in fonts_map or is_regular:
                fonts_map[name] = entry.fname
    except ImportError:
        pass

    # 2. Fallback / Augmentation: Direct filesystem traversal
    if len(fonts_map) < 5:
        font_extensions = (".ttf", ".otf", ".ttc", ".TTF", ".OTF", ".TTC")
        for font_dir in get_system_font_directories():
            try:
                for root, _, files in os.walk(font_dir):
                    for file in files:
                        if file.endswith(font_extensions):
                            full_path = os.path.join(root, file)
                            try:
                                f = ImageFont.truetype(full_path, 24)
                                name_tuple = f.getname()
                                family = name_tuple[0].strip()
                                if family and family not in fonts_map:
                                    fonts_map[family] = full_path
                            except Exception:
                                stem = Path(file).stem
                                if stem and stem not in fonts_map:
                                    fonts_map[stem] = full_path
            except Exception:
                continue

    if not fonts_map:
        fonts_map["Default"] = "default"

    # Sort dictionary alphabetically by font name (case-insensitive)
    _FONT_CACHE = dict(sorted(fonts_map.items(), key=lambda x: x[0].lower()))
    return _FONT_CACHE


def get_available_fonts() -> List[str]:
    """Return a sorted list of all available system font family names."""
    return list(get_system_fonts_map().keys())


def resolve_font_path(font_name: Optional[str]) -> Optional[str]:
    """Resolve human-readable font family name or path into an absolute font file path."""
    if not font_name:
        return None

    # Check cached system fonts map
    fonts_map = get_system_fonts_map()
    if font_name in fonts_map:
        return fonts_map[font_name]

    # Try matplotlib findfont resolver
    try:
        import matplotlib.font_manager as fm
        path = fm.findfont(font_name, fallback_to_default=False)
        if path and os.path.isfile(path):
            return path
    except Exception:
        pass

    # Check direct file path
    if os.path.isfile(font_name):
        return font_name

    return None


# ==============================================================================
# Parametric 3D Text Object
# ==============================================================================

class TextObject(MeshObject):
    """
    Parametric 3D Text Object.
    Converts a string into an extruded 3D mesh with an exact, continuous 3D Signed Distance Field.
    Supports customizable cross-platform fonts, font height, extrusion depth, round beveling, origin alignment, and STL export.
    """

    def __init__(
        self,
        text: str = "CAD",
        font_size: float = 20.0,
        depth: float = 5.0,
        font_name: Optional[str] = "Arial",
        bevel_radius: float = 0.0,
        origin_mode: str = "ground",
        raster_font_px: int = 72,
        resolution: Union[int, Tuple[int, int, int]] = 24,
        name: str = "TextObject",
        color: Tuple[int, int, int, int] = (240, 180, 50, 255)
    ):
        self._text: str = text
        self._font_size_mm: float = max(1.0, float(font_size))
        self._depth_mm: float = max(0.5, float(depth))
        self._font_name: Optional[str] = font_name
        self._bevel_radius: float = max(0.0, float(bevel_radius))
        self._origin_mode: str = origin_mode.lower()
        self._raster_font_px: int = max(32, int(raster_font_px))

        # 2D EDT SDF Grid Cache
        self._sdf_2d_grid: Optional[np.ndarray] = None
        self._mm_per_px: float = 0.1
        self._width_mm: float = 20.0
        self._height_mm: float = 20.0
        self._pad_px: int = 20
        self._origin_x_mm: float = 0.0
        self._origin_y_mm: float = 0.0
        self._effective_resolution: Tuple[int, int, int] = (24, 24, 6)

        super().__init__(name=name, color=color, mesh_resolution=resolution)
        self._generate_2d_sdf_grid()
        self.construct_mesh(resolution=resolution)

    # ---------------- Properties ----------------

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, val: str) -> None:
        if val != self._text:
            self._text = val
            self._generate_2d_sdf_grid()
            self.construct_mesh()

    @property
    def font_name(self) -> Optional[str]:
        return self._font_name

    @font_name.setter
    def font_name(self, val: Optional[str]) -> None:
        if val != self._font_name:
            self._font_name = val
            self._generate_2d_sdf_grid()
            self.construct_mesh()

    @property
    def font_size(self) -> float:
        return self._font_size_mm

    @font_size.setter
    def font_size(self, val: float) -> None:
        self._font_size_mm = max(1.0, float(val))
        self._generate_2d_sdf_grid()
        self.construct_mesh()

    @property
    def depth(self) -> float:
        return self._depth_mm

    @depth.setter
    def depth(self, val: float) -> None:
        self._depth_mm = max(0.5, float(val))
        self.construct_mesh()

    @property
    def bevel_radius(self) -> float:
        return self._bevel_radius

    @bevel_radius.setter
    def bevel_radius(self, val: float) -> None:
        self._bevel_radius = max(0.0, float(val))
        self.construct_mesh()

    @property
    def origin_mode(self) -> str:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, val: str) -> None:
        self._origin_mode = val.lower()
        self.construct_mesh()

    @property
    def resolution_per_line(self) -> Union[int, Tuple[int, int, int]]:
        """Grid resolution setting (cells per line height or explicit (Nx, Ny, Nz) tuple)."""
        return self.mesh_resolution

    @resolution_per_line.setter
    def resolution_per_line(self, val: Union[int, Tuple[int, int, int]]) -> None:
        self.mesh_resolution = val
        self.construct_mesh(resolution=val)

    @property
    def effective_resolution(self) -> Tuple[int, int, int]:
        """Actual evaluated 3D grid resolution (Nx, Ny, Nz) for current text dimensions."""
        return self._effective_resolution

    @property
    def width(self) -> float:
        """Physical text bounding box width in millimeters."""
        return self._width_mm

    @property
    def height(self) -> float:
        """Physical text bounding box height in millimeters."""
        return self._height_mm

    # ---------------- 2D Signed Distance Grid Generation ----------------

    def _load_font(self, font_size_px: int) -> ImageFont.ImageFont:
        """Load requested TrueType / OpenType font or fallback to system fonts / default."""
        # 1. Resolve path using font_manager
        resolved_path = resolve_font_path(self._font_name)
        if resolved_path:
            try:
                return ImageFont.truetype(resolved_path, font_size_px)
            except Exception:
                pass

        # 2. Standard cross-platform fallback families
        fallbacks = ["Arial", "DejaVu Sans", "Liberation Sans", "Helvetica", "Ubuntu", "Segoe UI", "Calibri", "FreeSans"]
        for fallback_name in fallbacks:
            fb_path = resolve_font_path(fallback_name)
            if fb_path:
                try:
                    return ImageFont.truetype(fb_path, font_size_px)
                except Exception:
                    pass

        # 3. Built-in default font
        return ImageFont.load_default()

    def _generate_2d_sdf_grid(self) -> None:
        """
        Rasterize text string onto a 2D high-res bitmap and compute the Euclidean
        Distance Transform (EDT) to produce a precise 2D continuous Signed Distance Field.
        Supports single-line and multi-line strings with exact physical millimeter scaling.
        """
        display_text = self._text if self._text.strip() else " "
        font = self._load_font(self._raster_font_px)

        # Measure reference cap-height in pixels (height of capital 'H')
        # This defines the physical scale: font_size_mm corresponds to cap_h_px.
        ref_bbox = font.getbbox("H")
        cap_h_px = max(1.0, float(ref_bbox[3] - ref_bbox[1]))

        # Measure full multiline text bounding box in pixel coordinates
        dummy_img = Image.new("L", (1, 1), 0)
        dummy_draw = ImageDraw.Draw(dummy_img)
        bbox = dummy_draw.multiline_textbbox((0, 0), display_text, font=font, align="center")
        w_px = int(math.ceil(max(1.0, bbox[2] - bbox[0])))
        h_px = int(math.ceil(max(1.0, bbox[3] - bbox[1])))

        # Add generous padding so distance transform accurately radiates outward
        pad = int(math.ceil(max(16, self._raster_font_px * 0.4)))
        self._pad_px = pad
        img_w = int(w_px + 2 * pad)
        img_h = int(h_px + 2 * pad)

        # Render monochrome glyph mask (supports multiline)
        img = Image.new("L", (img_w, img_h), 0)
        draw = ImageDraw.Draw(img)
        draw.multiline_text((pad - bbox[0], pad - bbox[1]), display_text, fill=255, font=font, align="center")

        arr = np.array(img, dtype=bool)

        # Euclidean Distance Transform for inside and outside regions
        d_in = distance_transform_edt(arr)
        d_out = distance_transform_edt(~arr)
        sdf_grid_px = d_out - d_in

        # Physical millimeter scaling: 1 line cap-height = font_size_mm
        self._mm_per_px = self._font_size_mm / float(cap_h_px)
        self._width_mm = float(w_px * self._mm_per_px)
        self._height_mm = float(h_px * self._mm_per_px)
        self._sdf_2d_grid = (sdf_grid_px * self._mm_per_px).astype(np.float32)

        # Coordinate origin references (XY centered)
        x_min = -self._width_mm / 2.0
        y_max = self._height_mm / 2.0
        self._origin_x_mm = x_min - pad * self._mm_per_px
        self._origin_y_mm = y_max + pad * self._mm_per_px

    # ---------------- 3D Signed Distance Function (SDF) ----------------

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate exact 3D extruded Signed Distance Function in local space.
        Extrudes the 2D EDT distance field along the Z axis with optional beveling.
        """
        if self._sdf_2d_grid is None:
            return 0.0

        pts = np.asarray(point, dtype=np.float32)
        is_single = (pts.ndim == 1)
        pts_reshaped = pts.reshape(-1, 3)

        xs = pts_reshaped[:, 0]
        ys = pts_reshaped[:, 1]
        zs = pts_reshaped[:, 2]

        # 1. Map 3D (X, Y) to 2D bitmap pixel coordinates
        col = (xs - self._origin_x_mm) / self._mm_per_px
        row = (self._origin_y_mm - ys) / self._mm_per_px

        coords = np.vstack([row, col])
        # Fast bilinear interpolation from 2D EDT grid
        d_2d = map_coordinates(self._sdf_2d_grid, coords, order=1, mode="nearest")

        # Bounds extension for queries far outside bitmap bounds
        pad_mm = self._pad_px * self._mm_per_px
        x_half = self._width_mm / 2.0 + pad_mm
        y_half = self._height_mm / 2.0 + pad_mm
        out_x = np.maximum(np.abs(xs) - x_half, 0.0)
        out_y = np.maximum(np.abs(ys) - y_half, 0.0)
        d_2d = d_2d + np.sqrt(out_x * out_x + out_y * out_y)

        # 2. Extrusion along Z axis
        if self._origin_mode == "ground":
            z_center = self._depth_mm / 2.0
        else:
            z_center = 0.0

        half_depth = self._depth_mm / 2.0
        dz = np.abs(zs - z_center) - half_depth

        # 3. Exact 3D Extrusion SDF Formula: min(max(d_2d, dz), 0) + ||max([d_2d, dz], 0)||
        vx = d_2d
        vy = dz
        max_comp = np.maximum(vx, vy)
        inside_dist = np.minimum(max_comp, 0.0)
        outside_dist = np.linalg.norm(np.column_stack([np.maximum(vx, 0.0), np.maximum(vy, 0.0)]), axis=-1)
        d_3d = inside_dist + outside_dist

        # 4. Apply optional round beveling (isosurface offset)
        if self._bevel_radius > 0.0:
            d_3d -= self._bevel_radius

        return float(d_3d[0]) if is_single else d_3d

    def update_parameters(
        self,
        text: Optional[str] = None,
        font_name: Optional[str] = None,
        font_size: Optional[float] = None,
        depth: Optional[float] = None,
        bevel_radius: Optional[float] = None,
        origin_mode: Optional[str] = None,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None
    ) -> None:
        """Update multiple text parameters dynamically and reconstruct the mesh."""
        regen_2d = False
        if text is not None and text != self._text:
            self._text = text
            regen_2d = True
        if font_name is not None and font_name != self._font_name:
            self._font_name = font_name
            regen_2d = True
        if font_size is not None:
            new_fs = max(1.0, float(font_size))
            if new_fs != self._font_size_mm:
                self._font_size_mm = new_fs
                regen_2d = True
        if depth is not None:
            self._depth_mm = max(0.5, float(depth))
        if bevel_radius is not None:
            self._bevel_radius = max(0.0, float(bevel_radius))
        if origin_mode is not None:
            self._origin_mode = origin_mode.lower()

        if regen_2d or self._sdf_2d_grid is None:
            self._generate_2d_sdf_grid()

        res = resolution if resolution is not None else self.mesh_resolution
        self.construct_mesh(resolution=res)

    def compute_grid_resolution(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None
    ) -> Tuple[int, int, int]:
        """
        Compute anisotropic 3D grid resolution (Nx, Ny, Nz) based on resolution per line height.
        Automatically scales Nx proportionally with text length along the line,
        scales Ny proportionally with total text height for single or multi-line text,
        and scales Nz with extrusion depth.
        """
        raw_res = resolution if resolution is not None else self.mesh_resolution

        # If caller explicitly provided a 3-tuple (Nx, Ny, Nz), respect it
        if isinstance(raw_res, (tuple, list)) and len(raw_res) == 3:
            return (int(raw_res[0]), int(raw_res[1]), int(raw_res[2]))

        res_per_line = float(raw_res) if isinstance(raw_res, (int, float, np.number)) else 24.0
        res_per_line = max(8.0, res_per_line)

        # Reference line height / font size in mm
        line_h_mm = max(1.0, self._font_size_mm)
        voxel_size = line_h_mm / res_per_line

        # Bounding box dimensions in local space
        half_w = self._width_mm / 2.0 + self._bevel_radius
        half_h = self._height_mm / 2.0 + self._bevel_radius
        total_w = 2.0 * half_w + 3.0
        total_h = 2.0 * half_h + 3.0
        total_d = self._depth_mm + 2.0 * self._bevel_radius + 2.0

        # Calculate cells along each axis proportionally
        nx = int(round(total_w / voxel_size))
        ny = int(round(total_h / voxel_size))
        nz = int(round(total_d / voxel_size))

        min_nz = 8 if self._bevel_radius > 0.0 else 6
        nx = max(16, min(4096, nx))
        ny = max(16, min(4096, ny))
        nz = max(min_nz, min(256, nz))

        # Memory safety cap (max 12 million grid cells)
        max_total = 12_000_000
        total_vox = nx * ny * nz
        if total_vox > max_total:
            factor = (max_total / total_vox) ** (1.0 / 3.0)
            nx = max(16, int(nx * factor))
            ny = max(16, int(ny * factor))
            nz = max(min_nz, int(nz * factor))

        return (nx, ny, nz)

    def construct_mesh(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        simplify: bool = True,
        simplifier: Optional[Any] = None,
    ) -> None:
        """Extract canonical triangular mesh for the 3D text in local coordinates, simplified with MeshSimplifier."""
        vec_res = self.compute_grid_resolution(resolution)
        self._effective_resolution = vec_res

        mesher = SDFMesher(default_resolution=vec_res)

        half_w = self._width_mm / 2.0 + self._bevel_radius
        half_h = self._height_mm / 2.0 + self._bevel_radius

        if self._origin_mode == "ground":
            min_z = 0.0
            max_z = self._depth_mm + self._bevel_radius
        else:
            min_z = -self._depth_mm / 2.0 - self._bevel_radius
            max_z = self._depth_mm / 2.0 + self._bevel_radius

        pad_box = (
            np.array([-half_w - 1.5, -half_h - 1.5, min_z - 1.0], dtype=np.float32),
            np.array([half_w + 1.5, half_h + 1.5, max_z + 1.0], dtype=np.float32),
            np.array([2.0 * half_w + 3.0, 2.0 * half_h + 3.0, (max_z - min_z) + 2.0], dtype=np.float32)
        )

        verts, faces, v_norms, f_norms = mesher.mesh(
            sdf_func=self.signed_distance_local,
            bounding_box=pad_box,
            resolution=vec_res,
            gradient_func=self.signed_distance_gradient_local
        )

        if simplify and len(verts) > 0 and len(faces) > 0:
            try:
                from ..modeling.remesh import MeshSimplifier
                s = simplifier if simplifier is not None else MeshSimplifier()
                verts, faces = s.simplify(verts, faces)
            except Exception:
                pass

        self._vertices = verts
        self._faces = faces
        self._vertex_normals = v_norms
        self._normals = f_norms
        self._mesh_cached = True
        self.recompute_normals()


# Alias for naming preference
TextModel = TextObject

__all__ = [
    "TextObject",
    "TextModel",
    "get_system_font_directories",
    "get_system_fonts_map",
    "get_available_fonts",
    "resolve_font_path",
]
