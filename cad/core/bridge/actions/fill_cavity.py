"""Detect and fill or extract hollow cavities in the active model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class FillCavityAction(BridgeAction):
    action_type = "fill_cavity"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        target = action.get("target")
        close_holes = bool(action.get("close_internal_holes", True))
        overlap = float(action.get("buffer_overlap", 0.5))
        plug_only = bool(action.get("plug_only", False))
        algo = action.get("algorithm")
        model = self.get_active_model(bridge)
        target_obj = bridge._find_object_by_name(model, target) if target else model
        if target_obj is None:
            return

        if algo:
            from ...analysis.topology import detect_hollow_spaces
            from cad.scene import CSGOperation, SDFGroup

            cav_infos = detect_hollow_spaces(
                target_obj,
                axis=str(action.get("axis", "Z")),
                step=float(action.get("step", 0.5)),
                min_volume=float(action.get("min_volume", 50.0)),
                min_coord=action.get("min_coord"),
                max_coord=action.get("max_coord"),
                algorithm=str(algo),
                auto_cap=bool(action.get("auto_cap", False)),
            )
            if cav_infos:
                plug_parts = [c.part for c in cav_infos]
                if plug_only:
                    result_part = (
                        plug_parts[0]
                        if len(plug_parts) == 1
                        else SDFGroup(
                            objects=plug_parts,
                            op=CSGOperation.UNION,
                            name=f"{getattr(target_obj, 'name', 'Model')}_Plugs",
                        )
                    )
                else:
                    result_part = SDFGroup(
                        objects=[target_obj] + plug_parts,
                        op=CSGOperation.UNION,
                        name=f"{getattr(target_obj, 'name', 'Model')}_Solidified",
                    )
            else:
                print(f"[CollabBridge] No cavities detected with algorithm '{algo}'. Model unchanged.")
                result_part = target_obj
        else:
            from ...modeling.features import extract_cavity, fill_cavity

            if plug_only:
                result_part = extract_cavity(target_obj, close_internal_holes=close_holes, buffer_overlap=overlap)
            else:
                result_part = fill_cavity(target_obj, close_internal_holes=close_holes, buffer_overlap=overlap)

        if app and app.active_scene:
            app.active_scene.model = result_part
        if hasattr(app, "renderer"):
            app.renderer.mark_dirty(reload_geometry=True)
        if hasattr(app, "rebuild_scene_objects_tree"):
            app.rebuild_scene_objects_tree(result_part)
        print(f"[CollabBridge] Cavity operation completed: '{getattr(result_part, 'name', 'Model')}'")
