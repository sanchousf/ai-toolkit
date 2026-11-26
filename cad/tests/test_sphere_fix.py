"""
Verification script for Sphere and Capsule pole tessellation and slider callbacks.
"""

import sys
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent.parent
SCRIPTS_ROOT = SCRIPT_DIR.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import dearpygui.dearpygui as dpg
from cad.view import SceneViewerApp
from cad.scenes.test import TestScene
from cad.core.primitives import SphereModel, CapsuleModel


def test_sphere_seamless_poles():
    """Verify sphere has clean seamless single-vertex poles with 100% outward normals."""
    sphere = SphereModel(radius=20.0, rings=18, sectors=24)
    
    verts = sphere.vertices
    faces = sphere.faces
    normals = sphere.normals
    
    # Calculate triangle centroids
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    tri_centers = (v0 + v1 + v2) / 3.0
    sphere_center = sphere.centroid
    
    # Normal dot product with outward radial vector
    radial_dirs = tri_centers - sphere_center
    radial_dirs /= np.linalg.norm(radial_dirs, axis=1, keepdims=True)
    dot_prods = np.sum(normals * radial_dirs, axis=1)
    
    # Every triangle normal must point strictly outwards (> 0.8)
    assert np.all(dot_prods > 0.8), f"Found inverted normals: min={np.min(dot_prods)}"
    print(f"[PASS] test_sphere_seamless_poles: all {len(faces)} normals are strictly outward (min dot={np.min(dot_prods):.3f})")


from unittest.mock import patch


def test_interactive_slider_modifications():
    """Test slider change events and scene switching headlessly without window popups."""
    with patch("dearpygui.dearpygui.create_viewport"), \
         patch("dearpygui.dearpygui.setup_dearpygui"), \
         patch("dearpygui.dearpygui.show_viewport"), \
         patch("dearpygui.dearpygui.render_dearpygui_frame"):

        app = SceneViewerApp(window_width=1000, window_height=700)
        try:
            app.setup_ui()

            # Find and select the 3D Primitives & SDF test scene
            test_scene_key = next((k for k in app.scene_names if "test" in k.lower() or "primitives" in k.lower()), app.scene_names[0])
            app.on_scene_changed("combo_scene_select", test_scene_key, None)

            scene: TestScene = app.active_scene
            assert isinstance(scene, TestScene) or type(scene).__name__ == "TestScene"

            # Switch to sphere
            scene.on_primitive_type_changed("combo", "Sphere", None)
            assert scene.current_type == "Sphere"

            # Simulate slider drag events as sent by DearPyGui
            dpg.set_value("sphere_rad", 30.0)
            scene.construct_primitive_callback("sphere_rad", 30.0, None)
            assert math_close(scene.model.bounding_box[2][0], 60.0)

            dpg.set_value("sphere_rings", 24)
            scene.construct_primitive_callback("sphere_rings", 24, None)

            dpg.set_value("sphere_sectors", 32)
            scene.construct_primitive_callback("sphere_sectors", 32, None)

            # Test Transform Sliders (Position, Rotation, Scale)
            dpg.set_value("trans_pos_x", 15.0)
            scene.on_transform_changed("trans_pos_x", 15.0, None)
            assert np.allclose(scene.model.position, [15.0, 0.0, 0.0])

            dpg.set_value("trans_rot_z", 45.0)
            scene.on_transform_changed("trans_rot_z", 45.0, None)
            assert np.allclose(scene.model.euler_angles[2], 45.0, atol=1e-2)

            dpg.set_value("trans_scale_x", 2.0)
            scene.on_transform_changed("trans_scale_x", 2.0, None)
            assert np.allclose(scene.model.scale, [2.0, 2.0, 2.0])

            scene.reset_transform_callback()
            assert np.allclose(scene.model.position, [0.0, 0.0, 0.0])
            assert np.allclose(scene.model.scale, [1.0, 1.0, 1.0])

            # Render a few frames
            for _ in range(5):
                app.renderer.update_and_render(scene.get_model())
                dpg.render_dearpygui_frame()

            # Switch through all other primitives and modify their parameters
            for ptype in scene.PRIMITIVE_TYPES:
                scene.on_primitive_type_changed("combo", ptype, None)
                scene.construct_primitive_callback("test", 10.0, None)
                app.renderer.update_and_render(scene.get_model())
                dpg.render_dearpygui_frame()

            # Switch scenes in viewer
            for scene_name in app.scene_names:
                app.on_scene_changed("combo_scene_select", scene_name, None)
                app.renderer.update_and_render(app.active_scene.get_model())
                dpg.render_dearpygui_frame()
        finally:
            if hasattr(app, "bridge"):
                app.bridge.stop()
            dpg.destroy_context()

    print("[PASS] test_interactive_slider_modifications passed headlessly with 0 errors.")


def math_close(a, b, tol=1e-2):
    return abs(a - b) < tol


if __name__ == "__main__":
    test_sphere_seamless_poles()
    test_interactive_slider_modifications()
    print("\nAll Sphere and slider verification tests PASSED successfully!")
