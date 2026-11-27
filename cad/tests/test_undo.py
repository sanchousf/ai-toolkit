"""
Tests for Global Undo / Redo across all CAD viewport & viewer operations:
- UndoManager core stack, redo invalidation, max_history, suspend(), and merge_key coalescing
- PreviewRenderer gizmo transforms on MeshObjects & Bones (including reactive skinning deformation!)
- Scratchpad draw, individual erase, recolor, and clear-all undo/redo
- Custom 3D orbit pivot undo/redo
- SceneViewerApp visibility toggles, dynamic property edits, and bone/rig pose resets
"""

from __future__ import annotations
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from cad.core.common import UndoManager
from cad.core.geometry import Bone, ObjectGroup
from cad.core.geometry.enums import EulerOrder
from cad.core.primitives import BoxModel, CylinderModel
from cad.core.rendering.camera import FlyingCamera
from cad.core.rendering.preview import PreviewRenderer
from cad.core.scratchpad import DrawStroke


class TestUndoManagerCore:
    """Unit tests for UndoManager stack semantics, coalescing, and re-entrancy."""

    def test_record_undo_redo_and_redo_branch_clearing(self):
        um = UndoManager(max_history=50)
        state = {"val": 0}

        def set_val(v):
            state["val"] = v

        assert not um.can_undo and not um.can_redo
        assert um.undo() is None and um.redo() is None

        um.record("Set 1", lambda: set_val(0), lambda: set_val(1))
        set_val(1)
        um.record("Set 2", lambda: set_val(1), lambda: set_val(2))
        set_val(2)

        assert um.undo_count == 2
        assert um.undo_label == "Set 2"

        assert um.undo() == "Set 2"
        assert state["val"] == 1
        assert um.can_redo and um.redo_label == "Set 2"

        assert um.undo() == "Set 1"
        assert state["val"] == 0

        assert um.redo() == "Set 1"
        assert state["val"] == 1

        # Recording a new action clears redo stack
        um.record("Set 99", lambda: set_val(1), lambda: set_val(99))
        set_val(99)
        assert not um.can_redo
        assert um.undo_label == "Set 99"

    def test_merge_key_coalesces_slider_drags_into_single_step(self):
        um = UndoManager()
        val = {"x": 0.0}

        # Simulate 5 rapid slider callbacks with the same merge_key
        for step in (1.0, 2.0, 3.0, 4.0, 5.0):
            prev = val["x"]
            val["x"] = step
            um.record(
                "Move X",
                lambda p=prev: val.__setitem__("x", p),
                lambda n=step: val.__setitem__("x", n),
                merge_key="slider:x",
                merge_window_sec=5.0,
            )

        assert um.undo_count == 1
        um.undo()
        assert val["x"] == 0.0
        um.redo()
        assert val["x"] == 5.0

    def test_suspend_blocks_nested_recording_and_max_history_caps_stack(self):
        um = UndoManager(max_history=3)
        for i in range(5):
            um.record(f"Op {i}", lambda: None, lambda: None)
        assert um.undo_count == 3
        assert um.undo_label == "Op 4"

        with um.suspend():
            assert um.record("Ignored", lambda: None, lambda: None) is False
        assert um.undo_count == 3


class TestGlobalUndoRedoIntegration:
    """Verify global Undo/Redo across bones, skinning, scratchpad, pivots, visibility, and properties."""

    def test_renderer_undo_redo_bone_transform_and_skinned_mesh(self):
        cam = FlyingCamera(
            eye=np.array([0.0, -120.0, 20.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 20.0], dtype=np.float32),
        )
        renderer = PreviewRenderer(camera=cam, width=800, height=600, use_opengl=False)

        root = Bone.from_points("Root", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0], radius=2.5)
        elbow = root.add_child_bone_world("Elbow", [0.0, 0.0, 20.0], [0.0, 0.0, 40.0], radius=2.0)
        arm = CylinderModel(radius=4.0, height=40.0, segments=12, name="Arm").translate(0.0, 0.0, 20.0)
        root.skin(arm, skin_method="dual_quaternion")
        scene = ObjectGroup(objects=[arm, root], name="ArmRig")
        renderer._current_model = scene
        renderer.select_by_object(elbow)

        rest_verts = arm.get_vertices().copy()
        before_tf = elbow.transform.copy()

        # Simulate gizmo rotation edit recorded onto renderer.undo_manager
        elbow.set_pose_offset(0.0, 45.0, 0.0)
        after_tf = elbow.transform.copy()
        posed_verts = arm.get_vertices().copy()
        assert np.max(np.linalg.norm(posed_verts - rest_verts, axis=1)) > 2.0

        renderer.undo_manager.record(
            "Rotate Elbow",
            lambda tgt=elbow, tf=before_tf: renderer._restore_object_transform(tgt, tf),
            lambda tgt=elbow, tf=after_tf: renderer._restore_object_transform(tgt, tf),
        )

        # Undo restores bone transform AND reactively restores skinned arm mesh to rest pose!
        assert renderer.undo() == "Rotate Elbow"
        np.testing.assert_allclose(arm.get_vertices(), rest_verts, atol=1e-3)

        # Redo re-applies bone rotation AND deforms arm mesh again!
        assert renderer.redo() == "Rotate Elbow"
        np.testing.assert_allclose(arm.get_vertices(), posed_verts, atol=1e-3)

    def test_renderer_undo_redo_scratchpad_draw_erase_recolor_clear_and_pivot(self):
        cam = FlyingCamera(
            eye=np.array([0.0, -150.0, 20.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 20.0], dtype=np.float32),
        )
        renderer = PreviewRenderer(camera=cam, width=800, height=600, use_opengl=False)
        sp = renderer.scratchpad

        # 1. Draw stroke via mouse lifecycle
        sp.on_mouse_down((380.0, 300.0), cam, 800, 600)
        sp.on_mouse_drag((420.0, 300.0), cam, 800, 600)
        sp.on_mouse_up()
        assert len(sp.strokes) == 1
        s1 = sp.strokes[0]
        orig_color = s1.color

        # 2. Recolor stroke
        sp.recolor_stroke(0, "red")
        red_color = s1.color
        assert red_color != orig_color

        # 3. Set custom 3D orbit pivot
        pivot_pt = np.array([12.0, 34.0, 56.0], dtype=np.float32)
        renderer.set_custom_orbit_pivot(pivot_pt)
        np.testing.assert_allclose(renderer.custom_orbit_pivot, pivot_pt, atol=1e-4)

        # 4. Erase individual stroke
        assert sp.remove_stroke(s1) is s1
        assert len(sp.strokes) == 0

        # Now unwind everything in reverse order with Global Undo!
        assert renderer.undo() == f"Erase Stroke #{s1.stroke_id}"
        assert sp.strokes == [s1]

        assert renderer.undo() == "Set Orbit Pivot"
        assert renderer.custom_orbit_pivot is None

        assert renderer.undo() == f"Recolor Stroke #{s1.stroke_id}"
        assert s1.color == orig_color

        assert renderer.undo() == f"Draw Stroke #{s1.stroke_id}"
        assert len(sp.strokes) == 0

        # Redo all 4 steps!
        assert renderer.redo() == f"Draw Stroke #{s1.stroke_id}"
        assert sp.strokes == [s1]
        assert renderer.redo() == f"Recolor Stroke #{s1.stroke_id}"
        assert s1.color == red_color
        assert renderer.redo() == "Set Orbit Pivot"
        np.testing.assert_allclose(renderer.custom_orbit_pivot, pivot_pt, atol=1e-4)
        assert renderer.redo() == f"Erase Stroke #{s1.stroke_id}"
        assert len(sp.strokes) == 0

        # Test Clear All undo/redo
        sp.strokes.append(s1)
        sp.clear()
        assert len(sp.strokes) == 0
        assert renderer.undo() == "Clear 1 Strokes"
        assert sp.strokes == [s1]
        assert renderer.redo() == "Clear 1 Strokes"
        assert len(sp.strokes) == 0

    def test_viewer_undo_redo_visibility_and_dynamic_properties(self):
        from cad.view import SceneViewerApp

        box = BoxModel(10.0, 20.0, 30.0, name="UndoBox")
        renderer = PreviewRenderer(width=640, height=480, use_opengl=False)
        renderer._current_model = box
        renderer.select_by_object(box)

        app = SceneViewerApp.__new__(SceneViewerApp)
        app.renderer = renderer
        app.undo_manager = renderer.undo_manager
        app.active_scene = None
        app.status_message = ""
        app.on_model_modified = MagicMock()
        app.get_model_safe = MagicMock(return_value=box)
        app.rebuild_scene_objects_tree = MagicMock()
        app.update_stats_ui = MagicMock()
        app._update_selected_info_labels = MagicMock()
        app._build_dynamic_properties_ui = MagicMock()
        app._sync_scratchpad_ui = MagicMock()

        mock_dpg = MagicMock()
        mock_dpg.does_item_exist.return_value = False

        with patch("cad.view.dpg", mock_dpg):
            # 1. Visibility toggle
            app._toggle_object_visibility(box, False)
            assert box.visible is False

            # 2. Rename
            app._on_dynamic_prop_changed(None, "RenamedBox", ("name", str))
            assert box.name == "RenamedBox"

            # 3. Position edit (two rapid edits coalesce into one undo step!)
            app._on_dynamic_prop_changed(None, [5.0, 0.0, 0.0], ("position", "float3"))
            app._on_dynamic_prop_changed(None, [15.0, 25.0, 35.0], ("position", "float3"))
            np.testing.assert_allclose(box.position, [15.0, 25.0, 35.0], atol=1e-4)

            # 4. EulerOrder enum edit
            app._on_dynamic_prop_changed(None, "ZYX", ("euler_order", ("enum", EulerOrder)))
            assert box.euler_order == EulerOrder.ZYX

            # Unwind all 4 steps via _on_undo_clicked
            app._on_undo_clicked()
            assert box.euler_order == EulerOrder.XYZ

            app._on_undo_clicked()
            np.testing.assert_allclose(box.position, [0.0, 0.0, 0.0], atol=1e-4)

            app._on_undo_clicked()
            assert box.name == "UndoBox"

            app._on_undo_clicked()
            assert box.visible is True

            # Redo all 4 steps via _on_redo_clicked
            app._on_redo_clicked()
            assert box.visible is False
            app._on_redo_clicked()
            assert box.name == "RenamedBox"
            app._on_redo_clicked()
            np.testing.assert_allclose(box.position, [15.0, 25.0, 35.0], atol=1e-4)
            app._on_redo_clicked()
            assert box.euler_order == EulerOrder.ZYX
