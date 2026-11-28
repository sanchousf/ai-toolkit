"""Main-thread viewer action to build & skin a humanoid rig from Guide Pins."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class AutoRigAction(BridgeAction):
    action_type = "auto_rig"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        renderer = getattr(app, "renderer", None) if app is not None else None
        if renderer is None:
            return

        model = self.get_active_model(bridge)
        target_name = action.get("target")
        target_obj = bridge._find_object_by_name(model, target_name) if (target_name and model is not None) else model
        if target_obj is None:
            return

        guides_dict = action.get("guides")
        if isinstance(guides_dict, dict):
            from ...rigging.auto_rig import RigGuideSet

            renderer.rig_guides = RigGuideSet.from_dict(guides_dict)
            renderer._sync_guide_pin_handles()

        method = str(action.get("weight_method", "voxel"))
        include_fingers = bool(action.get("include_fingers", True))
        voxel_res = int(action.get("voxel_res", 56))
        clear_guides = bool(action.get("clear_guides", True))

        res = renderer.build_rig_from_active_guides(
            target_obj,
            weight_method=method,
            include_fingers=include_fingers,
            voxel_res=voxel_res,
            auto_detect_if_missing=True,
            clear_guides=clear_guides,
        )
        if hasattr(app, "check_scene_hierarchy_changes"):
            app.check_scene_hierarchy_changes(model=model, force=True)
        print(
            f"[CollabBridge] Auto-Rig completed: {res.bone_count} bones, "
            f"method={res.weight_method}, {res.elapsed_seconds:.2f}s"
        )
