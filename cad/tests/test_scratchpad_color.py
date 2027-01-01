"""
Unit tests for CAD scratchpad stroke color management, palette presets,
color serialization in JSON annotations, and CollabBridge color endpoints.
"""

from __future__ import annotations
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from cad.core.scratchpad.scratchpad import (
    DrawStroke,
    SceneScratchpad,
    DEFAULT_STROKE_PALETTE,
    parse_stroke_color,
    color_to_name,
)


def test_parse_stroke_color_palette_names():
    """Verify parsing predefined color names (case-insensitive)."""
    assert parse_stroke_color("yellow") == (255, 215, 0, 255)
    assert parse_stroke_color("Red") == (255, 69, 58, 255)
    assert parse_stroke_color("GREEN") == (50, 215, 75, 255)
    assert parse_stroke_color("blue") == (10, 132, 255, 255)
    assert parse_stroke_color("Cyan") == (0, 220, 255, 255)
    assert parse_stroke_color("purple") == (191, 90, 242, 255)
    assert parse_stroke_color("orange") == (255, 159, 10, 255)
    assert parse_stroke_color("white") == (255, 255, 255, 255)


def test_parse_stroke_color_hex():
    """Verify parsing 6-digit and 8-digit hex strings."""
    assert parse_stroke_color("#FF0000") == (255, 0, 0, 255)
    assert parse_stroke_color("00FF00") == (0, 255, 0, 255)
    assert parse_stroke_color("#0000FF80") == (0, 0, 255, 128)
    assert parse_stroke_color("12345678") == (18, 52, 86, 120)


def test_parse_stroke_color_sequences():
    """Verify parsing tuple/list sequences of ints and normalized floats."""
    assert parse_stroke_color((255, 128, 0)) == (255, 128, 0, 255)
    assert parse_stroke_color([100, 150, 200, 255]) == (100, 150, 200, 255)
    # Normalized floats (0.0 .. 1.0)
    assert parse_stroke_color([1.0, 0.0, 0.0, 1.0]) == (255, 0, 0, 255)
    assert parse_stroke_color((0.0, 1.0, 0.0)) == (0, 255, 0, 255)


def test_parse_stroke_color_invalid():
    """Verify errors for invalid color representations."""
    with pytest.raises(ValueError, match="Unknown color name"):
        parse_stroke_color("not_a_color")
    with pytest.raises(ValueError, match="Color tuple must have 3 or 4 components"):
        parse_stroke_color([255, 0])
    with pytest.raises(TypeError, match="Cannot parse color of type"):
        parse_stroke_color(12345)


def test_color_to_name():
    """Verify matching colors to palette names or returning hex."""
    assert color_to_name((255, 215, 0, 255)) == "yellow"
    assert color_to_name((255, 69, 58, 255)) == "red"
    # Custom non-palette color returns hex
    assert color_to_name((16, 32, 48, 255)) == "#102030"


def test_scratchpad_color_management():
    """Verify SceneScratchpad color setting, cycling, and recoloring."""
    sp = SceneScratchpad()
    assert sp.stroke_color == DEFAULT_STROKE_PALETTE["yellow"]
    assert sp.active_color_name == "yellow"

    # Set by name
    sp.set_color("red")
    assert sp.stroke_color == (255, 69, 58, 255)
    assert sp.active_color_name == "red"

    # Set by hex
    sp.set_color("#00FFCC")
    assert sp.stroke_color == (0, 255, 204, 255)

    # Cycle color
    sp.set_color("yellow")
    name, col = sp.cycle_color()
    assert name == "red"
    assert col == DEFAULT_STROKE_PALETTE["red"]
    assert sp.active_color_name == "red"

    # Reverse cycle
    name, col = sp.cycle_color(reverse=True)
    assert name == "yellow"
    assert col == DEFAULT_STROKE_PALETTE["yellow"]


def test_multi_color_strokes_and_json_serialization():
    """Verify independent strokes keep different colors and serialize to JSON correctly."""
    sp = SceneScratchpad()

    # Stroke 1: Yellow
    sp.set_color("yellow")
    s1 = DrawStroke(1, color=sp.stroke_color)
    s1.add_point((10, 10), np.array([0, 0, 0]))
    s1.add_point((20, 20), np.array([10, 0, 0]))
    sp.strokes.append(s1)

    # Stroke 2: Red (e.g. cut/delete action)
    sp.set_color("red")
    s2 = DrawStroke(2, color=sp.stroke_color)
    s2.add_point((30, 30), np.array([0, 10, 0]))
    s2.add_point((40, 40), np.array([10, 10, 0]))
    sp.strokes.append(s2)

    # Stroke 3: Green (e.g. addition action)
    sp.set_color("green")
    s3 = DrawStroke(3, color=sp.stroke_color)
    s3.add_point((50, 50), np.array([0, 20, 0]))
    s3.add_point((60, 60), np.array([10, 20, 0]))
    sp.strokes.append(s3)

    # Verify colors are distinct
    assert s1.color == (255, 215, 0, 255)
    assert s2.color == (255, 69, 58, 255)
    assert s3.color == (50, 215, 75, 255)

    # Recolor stroke 1 to blue
    ok = sp.recolor_stroke(0, "blue")
    assert ok is True
    assert s1.color == (10, 132, 255, 255)

    # Recolor by stroke_id
    ok = sp.recolor_stroke(3, "purple")
    assert ok is True
    assert s3.color == (191, 90, 242, 255)

    # Recolor non-existent stroke
    assert sp.recolor_stroke(999, "cyan") is False

    # Check JSON annotations summary
    summary = sp.get_annotations_summary()
    assert summary["stroke_count"] == 3
    assert summary["active_color_name"] == "green"
    assert "available_palette" in summary
    assert "yellow" in summary["available_palette"]

    # Verify stroke JSON entries contain color, color_rgba, color_hex, and color_name
    st0 = summary["strokes"][0]
    assert st0["stroke_id"] == 1
    assert st0["color"] == [10, 132, 255, 255]
    assert st0["color_rgba"] == [10, 132, 255, 255]
    assert st0["color_hex"] == "#0A84FF"
    assert st0["color_name"] == "blue"

    st1 = summary["strokes"][1]
    assert st1["stroke_id"] == 2
    assert st1["color"] == [255, 69, 58, 255]
    assert st1["color_hex"] == "#FF453A"
    assert st1["color_name"] == "red"

    st2 = summary["strokes"][2]
    assert st2["stroke_id"] == 3
    assert st2["color"] == [191, 90, 242, 255]
    assert st2["color_hex"] == "#BF5AF2"
    assert st2["color_name"] == "purple"


def test_stroke_conversions_preserve_color():
    """Verify converting colored strokes to PolylineModel and CADPart retains stroke color."""
    sp = SceneScratchpad()
    sp.set_color("cyan")
    s = DrawStroke(1, color=sp.stroke_color)
    s.add_point((0, 0), np.array([0, 0, 0]))
    s.add_point((10, 10), np.array([10, 0, 0]))
    sp.strokes.append(s)

    poly = sp.stroke_to_polyline(0, thickness=2.0)
    assert poly is not None
    assert poly.color == (0, 220, 255, 255)

    solid = sp.stroke_to_sweep(0, radius=1.0)
    assert solid is not None
    assert solid.color == (0, 220, 255, 255)


def test_collab_bridge_color_endpoints_and_actions():
    """Verify CollabBridge handles color queries, commands, and actions."""
    from cad.core.bridge.bridge import CollabBridge

    app_mock = MagicMock()
    app_mock.renderer.scratchpad = SceneScratchpad()
    bridge = CollabBridge(app_mock, port=0)

    # 1. Action set_stroke_color (active)
    bridge.queue_action({"type": "set_stroke_color", "color": "red"})
    bridge.process_pending_actions()
    assert app_mock.renderer.scratchpad.active_color_name == "red"
    assert app_mock.renderer.scratchpad.stroke_color == (255, 69, 58, 255)

    # 2. Add a stroke and recolor it via action
    s = DrawStroke(1, color=(255, 215, 0, 255))
    s.add_point((0, 0), np.array([0, 0, 0]))
    s.add_point((10, 10), np.array([10, 0, 0]))
    app_mock.renderer.scratchpad.strokes.append(s)

    bridge.queue_action({"type": "set_stroke_color", "color": "green", "stroke_index": 0})
    bridge.process_pending_actions()
    assert s.color == (50, 215, 75, 255)


def test_viewer_color_callbacks_dpg_signatures():
    """Verify viewer scratchpad color callbacks handle DPG arguments without crashing."""
    from cad.view import SceneViewerApp

    viewer = SceneViewerApp.__new__(SceneViewerApp)
    viewer.renderer = MagicMock()
    viewer.renderer.scratchpad = SceneScratchpad()
    viewer.status_message = ""

    # Mock DPG functions
    with patch("cad.view.dpg.does_item_exist", return_value=True), \
         patch("cad.view.dpg.set_value") as mock_set_value, \
         patch("cad.view.dpg.configure_item") as mock_config_item, \
         patch("cad.view.dpg.get_value", return_value=[0.0, 1.0, 0.0, 1.0]):

        # 1. Test _on_scratchpad_color_selected directly and with DPG 3-arg callback
        viewer._on_scratchpad_color_selected("blue")
        assert viewer.renderer.scratchpad.active_color_name == "blue"
        viewer.renderer.mark_dirty.assert_called_with(False)

        # Button lambda simulation where user_data may be passed or fallback to name
        btn_cb = lambda s, a, u, name="red": viewer._on_scratchpad_color_selected(u if u is not None else name)
        # DPG passing None for user_data
        btn_cb("btn_tag", None, None)
        assert viewer.renderer.scratchpad.active_color_name == "red"

        # DPG passing valid user_data
        btn_cb("btn_tag", None, "cyan")
        assert viewer.renderer.scratchpad.active_color_name == "cyan"

        # 2. Test _on_scratchpad_color_picker_changed with DPG 3-arg signature (uint8 0..255 and normalized floats)
        viewer._on_scratchpad_color_picker_changed("picker_tag", [255.0, 0.0, 0.0, 255.0], None)
        assert viewer.renderer.scratchpad.stroke_color == (255, 0, 0, 255)
        assert viewer.renderer.scratchpad.active_color_name == "#FF0000"

        viewer._on_scratchpad_color_picker_changed("picker_tag", [0.0, 1.0, 0.0, 1.0], None)
        assert viewer.renderer.scratchpad.stroke_color == (0, 255, 0, 255)

        # Fallback when app_data is None
        viewer._on_scratchpad_color_picker_changed("picker_tag", None, None)
        assert viewer.renderer.scratchpad.stroke_color == (0, 255, 0, 255)

        # 3. Test _on_recolor_last_stroke_clicked with DPG 3-arg signature
        s = DrawStroke(1, color=(255, 215, 0, 255))
        viewer.renderer.scratchpad.strokes = [s]
        viewer.renderer.scratchpad.stroke_color = (191, 90, 242, 255)
        viewer.renderer.scratchpad.active_color_name = "purple"
        viewer._on_recolor_last_stroke_clicked("btn_tag", None, None)
        assert s.color == (191, 90, 242, 255)

        # 4. Test key digit pressed
        with patch.object(viewer, "_is_text_input_or_modifier", return_value=False):
            viewer._on_key_digit_pressed(2)  # red
            assert viewer.renderer.scratchpad.active_color_name == "red"
            viewer._on_key_digit_pressed(8)  # white
            assert viewer.renderer.scratchpad.active_color_name == "white"



def test_color_utilities_all_formats_and_edge_cases():
    from cad.core.common.color import (
        color_to_hex,
        hex_to_rgba,
        normalize_color,
        quantity_color_to_rgba,
        rgba_to_quantity_color,
    )

    assert normalize_color(None) is not None
    assert normalize_color([]) is not None
    assert normalize_color([0.5]) == (128, 128, 128, 255)
    assert normalize_color([0.5, 0.25]) == (128, 128, 128, 64)
    assert normalize_color([100, 150, 200]) == (100, 150, 200, 255)
    assert normalize_color([100, 150, 200, 128, 99]) == (100, 150, 200, 128)
    assert normalize_color(object(), default=(1, 2, 3, 4)) == (1, 2, 3, 4)

    assert color_to_hex((255, 0, 128, 255), include_alpha=True) == "#FF0080FF"
    assert color_to_hex((255, 0, 128, 255), include_alpha=False) == "#FF0080"
    assert color_to_hex(None, default=(1, 2, 3, 4), include_alpha=False) == "#010203"

    assert hex_to_rgba(None, default=(1, 2, 3, 4)) == (1, 2, 3, 4)  # type: ignore[arg-type]
    assert hex_to_rgba("   ", default=(1, 2, 3, 4)) == (1, 2, 3, 4)
    assert hex_to_rgba("#F0A") == (255, 0, 170, 255)
    assert hex_to_rgba("#F0A8") == (255, 0, 170, 136)
    assert hex_to_rgba("#123456") == (0x12, 0x34, 0x56, 255)
    assert hex_to_rgba("#12345678") == (0x12, 0x34, 0x56, 0x78)
    assert hex_to_rgba("#12345", default=(1, 2, 3, 4)) == (1, 2, 3, 4)
    assert hex_to_rgba("#ZZZZZZ", default=(1, 2, 3, 4)) == (1, 2, 3, 4)

    assert rgba_to_quantity_color(None) is None
    qcol = rgba_to_quantity_color((200, 100, 50, 255))
    if qcol is not None:
        assert normalize_color(qcol) is not None
        assert quantity_color_to_rgba(qcol) is not None
    assert quantity_color_to_rgba(None, default=(9, 8, 7, 6)) == (9, 8, 7, 6)
