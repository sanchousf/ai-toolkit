"""Main-thread viewer action for Auto-Rig Guide Pin manipulation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class RigGuidesAction(BridgeAction):
    action_type = "rig_guides"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        app = bridge.app
        renderer = getattr(app, "renderer", None) if app is not None else None
        if renderer is None:
            return

        op = str(action.get("op", "auto_detect")).strip().lower()
        if op == "clear":
            renderer.clear_rig_guides()
            print("[CollabBridge] Cleared Auto-Rig Guide Pins.")
            return

        if op == "set_pin":
            pin = action.get("pin")
            pos = action.get("position")
            mirror = action.get("mirror", True)
            if pin and pos is not None:
                renderer.set_rig_guide_pin(str(pin), pos, mirror=bool(mirror))
                print(f"[CollabBridge] Updated Guide Pin '{pin}' -> {pos} (mirror={mirror})")
            return

        if op == "set_pins" and isinstance(action.get("pins"), dict):
            for k, v in action["pins"].items():
                renderer.set_rig_guide_pin(str(k), v, mirror=False)
            print(f"[CollabBridge] Updated {len(action['pins'])} Guide Pin(s).")
            return

        if op in ("add_child", "add_child_pin"):
            parent = action.get("parent") or action.get("pin")
            pos = action.get("position")
            if parent and pos is not None:
                created = renderer.add_rig_guide_pin(
                    str(parent),
                    pos,
                    relation="child",
                    name=action.get("pin_name"),
                    mirror=bool(action.get("mirror", False)),
                )
                print(f"[CollabBridge] Added child Guide Pin(s): {created} under '{parent}'.")
            return

        if op in ("add_parent", "add_parent_pin"):
            child = action.get("child") or action.get("pin")
            pos = action.get("position")
            if child and pos is not None:
                created = renderer.add_rig_guide_pin(
                    str(child),
                    pos,
                    relation="parent",
                    name=action.get("pin_name"),
                    mirror=bool(action.get("mirror", False)),
                )
                print(f"[CollabBridge] Added parent Guide Pin(s): {created} above '{child}'.")
            return

        if op in ("remove", "remove_pin", "delete", "delete_pin"):
            pin = action.get("pin")
            if pin:
                removed = renderer.remove_rig_guide_pin(
                    str(pin),
                    recursive=bool(action.get("recursive", False)),
                    mirror=bool(action.get("mirror", False)),
                )
                print(f"[CollabBridge] Removed Guide Pin(s): {removed}.")
            return

        if op in ("mirror", "mirror_pin", "mirror_branch"):
            pin = action.get("pin")
            if pin:
                recursive = bool(action.get("recursive", op == "mirror_branch"))
                mirrored = renderer.mirror_guide_pin(str(pin), recursive=recursive)
                print(f"[CollabBridge] Mirrored Guide Pin(s): {mirrored}.")
            return

        if op in ("copy", "copy_branch"):
            pin = action.get("pin")
            if pin:
                clip = renderer.copy_guide_branch(str(pin))
                cnt = clip.get("count", 0) if isinstance(clip, dict) else 0
                print(f"[CollabBridge] Copied Guide branch '{pin}' ({cnt} node(s)).")
            return

        if op in ("paste", "paste_branch", "paste_mirrored"):
            pin = action.get("pin") or action.get("parent") or action.get("target")
            if pin:
                do_mirror = bool(action.get("mirror", False)) or (op == "paste_mirrored")
                res = renderer.paste_guide_branch(str(pin), mirror=do_mirror)
                created = res.get("created", []) if isinstance(res, dict) else []
                print(f"[CollabBridge] Pasted {len(created)} Guide Pin(s) under '{pin}' (mirror={do_mirror}).")
            return

        if op in ("set_symmetry_axis", "symmetry", "symmetry_axis"):
            axis = action.get("axis")
            if axis is not None:
                ax_idx = renderer.set_rig_symmetry_axis(axis)
                print(f"[CollabBridge] Set rig symmetry axis -> {('X', 'Y', 'Z')[ax_idx]}.")
            return

        if op in ("attach", "attach_part", "attach_template"):
            parent = action.get("parent") or action.get("pin")
            tpl_arg = action.get("template")
            tpl_code = action.get("template_code")
            if tpl_code:
                active_scene = getattr(app, "active_scene", None)
                if active_scene is not None and hasattr(active_scene, "eval_rig_template"):
                    tpl_arg = active_scene.eval_rig_template(str(tpl_code))
                else:
                    from ....scene.sandbox.runner import eval_rig_template_sandboxed
                    tpl_arg = eval_rig_template_sandboxed(str(tpl_code))
            if parent and tpl_arg is not None:
                model = self.get_active_model(bridge)
                target_name = action.get("target")
                target_obj = bridge._find_object_by_name(model, target_name) if (target_name and model is not None) else model
                created = renderer.attach_template_to_guide(
                    str(parent),
                    tpl_arg,
                    prefix=str(action.get("prefix") or ""),
                    suffix=str(action.get("suffix") or ""),
                    mirror=bool(action.get("mirror", False)),
                    auto_detect_if_missing=bool(action.get("auto_detect", True)),
                    model=target_obj,
                )
                print(
                    f"[CollabBridge] Attached {len(created)} Guide Pin(s) from template to '{parent}' "
                    f"(mirror={bool(action.get('mirror', False))})."
                )
            return

        # Default: auto_detect
        model = self.get_active_model(bridge)
        target_name = action.get("target")
        target_obj = bridge._find_object_by_name(model, target_name) if (target_name and model is not None) else model
        if target_obj is None:
            return

        tpl_arg = action.get("template")
        tpl_code = action.get("template_code")
        if tpl_code:
            active_scene = getattr(app, "active_scene", None)
            if active_scene is not None and hasattr(active_scene, "eval_rig_template"):
                tpl_arg = active_scene.eval_rig_template(str(tpl_code))
            else:
                from ....scene.sandbox.runner import eval_rig_template_sandboxed
                tpl_arg = eval_rig_template_sandboxed(str(tpl_code))

        df_arg = action.get("detect_fingers")
        guides = renderer.auto_detect_rig_guides(
            target_obj,
            detect_eyes=bool(action.get("detect_eyes", True)),
            detect_fingers=None if df_arg is None else bool(df_arg),
            fill_missing_guides=bool(action.get("fill_missing_guides", False)),
            template=tpl_arg,
            scene=getattr(app, "active_scene", None),
        )
        print(
            f"[CollabBridge] Auto-detected {len(guides.pins)} Auto-Rig Guide Pins "
            f"(template={guides.metadata.get('template', 'humanoid')})."
        )
