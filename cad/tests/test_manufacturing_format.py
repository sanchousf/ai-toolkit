"""
Unit tests for 3D Manufacturing Format (3MF) model import and export engine.
Tests single meshes, assemblies, color groups, in-memory bytes, unit conversions,
CADExporter, CADLoader, and trimesh integration.
"""

from __future__ import annotations
import io
import os
import zipfile
from pathlib import Path
import numpy as np

from cad.core.geometry.object import MeshObject, ObjectGroup, CADPart
from cad.core.primitives import BoxModel, CylinderModel, SphereModel
from cad.core.io import (
    CADExporter,
    CADLoader,
    export_manufacturing_format,
    export_manufacturing_format_to_bytes,
    load_manufacturing_format,
    load_manufacturing_format_from_bytes,
    is_manufacturing_format_file,
    export_3mf,
    export_3mf_to_bytes,
    load_3mf,
    load_3mf_from_bytes,
    is_3mf_file,
)
from cad.core.io.manufacturing_format import (
    _matrix_to_3mf_transform,
    _3mf_transform_to_matrix,
    _color_to_hex,
    _hex_to_rgba,
    UNIT_TO_MM,
)
from cad.core.common.capabilities import get_available_formats


def test_manufacturing_format_transform_matrix_roundtrip():
    """Verify 4x4 matrix conversion to 12-number Manufacturing Format transform string and back."""
    # Identity
    ident = np.eye(4, dtype=np.float32)
    tf_str = _matrix_to_3mf_transform(ident)
    assert tf_str == "1 0 0 0 1 0 0 0 1 0 0 0"
    m_back = _3mf_transform_to_matrix(tf_str)
    assert np.allclose(ident, m_back)

    # Arbitrary affine matrix with rotation and translation
    M = np.array([
        [0.0, -1.0, 0.0, 15.5],
        [1.0, 0.0, 0.0, -20.0],
        [0.0, 0.0, 1.0, 35.25],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)
    s = _matrix_to_3mf_transform(M)
    M_rec = _3mf_transform_to_matrix(s)
    assert np.allclose(M, M_rec, atol=1e-5)


def test_manufacturing_format_color_helpers():
    """Verify hex color conversion and RGBA extraction."""
    c_blue = (64, 150, 240, 255)
    hex_str = _color_to_hex(c_blue)
    assert hex_str.upper() == "#4096F0FF"
    rgba = _hex_to_rgba(hex_str)
    assert rgba == c_blue

    # 6-char hex
    rgba_6 = _hex_to_rgba("#FF8000")
    assert rgba_6 == (255, 128, 0, 255)

    # 3-char hex
    rgba_3 = _hex_to_rgba("#F00")
    assert rgba_3 == (255, 0, 0, 255)


def test_manufacturing_format_export_and_load_single_mesh(tmp_path):
    """Verify single MeshObject export to Manufacturing Format (.3mf) and load roundtrip."""
    box = BoxModel(20.0, 30.0, 40.0, name="TestBox", color=(255, 50, 50, 255))
    out_file = tmp_path / "test_box.3mf"

    # Export via CADExporter with 3mf / manufacturing_format
    saved_path = CADExporter.export(box, out_file)
    assert saved_path == out_file
    assert out_file.is_file()
    assert out_file.stat().st_size > 0

    # Verify is_manufacturing_format_file detection
    assert is_manufacturing_format_file(out_file) is True
    assert is_3mf_file(out_file) is True
    assert is_manufacturing_format_file(out_file.read_bytes()) is True

    # Inspect zip structure
    with zipfile.ZipFile(out_file, "r") as zf:
        names = zf.namelist()
        assert "[Content_Types].xml" in names
        assert "_rels/.rels" in names
        assert "3D/3dmodel.model" in names
        model_xml = zf.read("3D/3dmodel.model").decode("utf-8")
        assert "TestBox" in model_xml
        assert "colorgroup" in model_xml

    # Load via CADLoader
    loaded = CADLoader.load(out_file)
    assert isinstance(loaded, MeshObject)
    assert loaded.name == "TestBox"
    assert len(loaded.vertices) == 8
    assert len(loaded.faces) == 12

    # Verify bounding box dimensions
    min_b, max_b, extents = loaded.bounding_box
    assert np.allclose(extents, [20.0, 30.0, 40.0], atol=1e-3)


def test_manufacturing_format_in_memory_export_and_load():
    """Verify in-memory bytes export and load without hitting disk."""
    cyl = CylinderModel(radius=10.0, height=25.0, name="Piston", color=(0, 200, 100, 255))

    # Test via export_manufacturing_format_to_bytes
    raw_bytes = export_manufacturing_format_to_bytes(cyl)
    assert isinstance(raw_bytes, bytes)
    assert len(raw_bytes) > 0
    assert raw_bytes[:4] == b"PK\x03\x04"

    loaded = load_manufacturing_format_from_bytes(raw_bytes, name="LoadedPiston")
    assert isinstance(loaded, MeshObject)
    assert len(loaded.vertices) > 0
    assert len(loaded.faces) > 0
    assert loaded.color is not None

    # Test via CADExporter with "manufacturing_format"
    raw_bytes2 = CADExporter.export_to_bytes(cyl, file_format="manufacturing_format")
    loaded2 = CADLoader.load_from_bytes(raw_bytes2, file_format="manufacturing_format")
    assert isinstance(loaded2, MeshObject)


def test_manufacturing_format_multi_part_assembly_roundtrip(tmp_path):
    """Verify multi-part assembly export with distinct objects and colors."""
    b = BoxModel(10.0, 10.0, 10.0, name="BaseBlock", color=(255, 0, 0, 255))
    s = SphereModel(radius=8.0, name="TopSphere", color=(0, 0, 255, 255))
    s.translate(0, 0, 15)

    assembly = ObjectGroup("MechanicalAssembly", [b, s])
    target = tmp_path / "assembly.3mf"

    export_manufacturing_format(assembly, target)
    assert target.is_file()

    # Verify XML contains both objects
    with zipfile.ZipFile(target, "r") as zf:
        xml_content = zf.read("3D/3dmodel.model").decode("utf-8")
        assert "BaseBlock" in xml_content
        assert "TopSphere" in xml_content

    # Load back via load_manufacturing_format
    loaded_group = load_manufacturing_format(target)
    assert isinstance(loaded_group, ObjectGroup)
    assert len(loaded_group.children) == 2

    names = {c.name for c in loaded_group.children}
    assert "BaseBlock" in names
    assert "TopSphere" in names


def test_manufacturing_format_unit_scaling(tmp_path):
    """Verify non-millimeter units (e.g. inches, cm) scale properly to millimeters on import."""
    box = BoxModel(1.0, 2.0, 3.0, name="InchBox")
    target = tmp_path / "inch_box.3mf"

    # Export with unit='inch'
    export_manufacturing_format(box, target, unit="inch")

    # Load back (should be scaled to mm by factor 25.4)
    loaded = load_manufacturing_format(target)
    min_b, max_b, extents = loaded.bounding_box
    expected_extents = np.array([1.0, 2.0, 3.0]) * 25.4
    assert np.allclose(extents, expected_extents, atol=1e-2)


def test_manufacturing_format_cadloader_convenience_methods(tmp_path):
    """Verify CADLoader.load_manufacturing_format and CADLoader.load_3mf convenience methods."""
    box = BoxModel(15, 15, 15, name="Cube")
    target = tmp_path / "cube.3mf"
    export_manufacturing_format(box, target)

    loaded1 = CADLoader.load_manufacturing_format(target)
    assert isinstance(loaded1, MeshObject)
    assert len(loaded1.vertices) == 8

    loaded2 = CADLoader.load_3mf(target)
    assert isinstance(loaded2, MeshObject)
    assert len(loaded2.vertices) == 8


def test_manufacturing_format_trimesh_interop():
    """Verify direct trimesh export and load with 3mf file_type works seamlessly without lxml."""
    import trimesh

    tm = trimesh.creation.box(extents=(12.0, 14.0, 16.0))
    tm_bytes = tm.export(file_type="3mf")
    assert isinstance(tm_bytes, bytes)
    assert tm_bytes[:4] == b"PK\x03\x04"

    loaded_scene = trimesh.load(io.BytesIO(tm_bytes), file_type="3mf")
    assert isinstance(loaded_scene, trimesh.Scene)
    assert len(loaded_scene.geometry) > 0


def test_manufacturing_format_in_get_available_formats():
    """Verify 3MF appears in available CAD formats."""
    fmts = get_available_formats(include_auto=True)
    assert "3MF" in fmts
    assert "AUTO" in fmts
    assert "STL" in fmts

    fmts_no_auto = get_available_formats(include_auto=False)
    assert "3MF" in fmts_no_auto
    assert "AUTO" not in fmts_no_auto


def test_manufacturing_format_corrupt_archive_handling(tmp_path):
    """Verify graceful CADDomainError on corrupt archive."""
    bad_file = tmp_path / "corrupt.3mf"
    bad_file.write_bytes(b"This is not a zip file at all")

    from cad.core.common.errors import CADDomainError
    try:
        load_manufacturing_format(bad_file)
        assert False, "Expected CADDomainError on corrupt Manufacturing Format file"
    except CADDomainError:
        pass


DATA_DIR = Path(__file__).resolve().parent / "data"


def test_manufacturing_format_production_extension_multi_file(tmp_path):
    """Verify loading multi-file 3MF packages with component paths (p:path) and config metadata."""
    sample_file = DATA_DIR / "test.3mf"
    assert sample_file.is_file(), f"Test asset not found: {sample_file}"
    loaded = load_manufacturing_format(sample_file)
    assert isinstance(loaded, MeshObject)
    assert loaded.name == "gsp12n"
    assert len(loaded.vertices) == 28975
    assert len(loaded.faces) == 58014
    min_b, max_b, extents = loaded.bounding_box
    assert np.allclose(extents, [220.0, 145.0, 10.0], atol=1e-1)


def test_manufacturing_format_production_multi_object_assembly(tmp_path):
    """Verify loading and roundtripping multi-object 3MF assembly packages (such as test1.3mf)."""
    sample_file = DATA_DIR / "test1.3mf"
    assert sample_file.is_file(), f"Test asset not found: {sample_file}"
    loaded = load_manufacturing_format(sample_file)
    assert isinstance(loaded, ObjectGroup)
    assert len(loaded.children) == 3
    child_names = [c.name for c in loaded.children]
    assert "Axolotl" in child_names
    assert "FRAME 1" in child_names
    assert "STAND 1" in child_names

    total_verts = sum(len(c.vertices) for c in loaded.children)
    total_faces = sum(len(c.faces) for c in loaded.children)
    assert total_verts == 8213
    assert total_faces == 16422

    # Roundtrip export and reload
    rt_path = tmp_path / "test1_roundtrip.3mf"
    export_manufacturing_format(loaded, rt_path)
    assert rt_path.is_file()

    reloaded = load_manufacturing_format(rt_path)
    assert isinstance(reloaded, ObjectGroup)
    assert len(reloaded.children) == 3
    assert sum(len(c.vertices) for c in reloaded.children) == 8213
    assert sum(len(c.faces) for c in reloaded.children) == 16422


