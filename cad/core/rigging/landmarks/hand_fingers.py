"""5-finger hand landmark detector (profile ``'hand_fingers'``)."""

from __future__ import annotations

from typing import Dict, Set, Tuple
import numpy as np

from .base import BaseLandmarkDetector, LandmarkContext


class HandFingersLandmarkDetector(BaseLandmarkDetector):
    """
    Detects 5-finger phalanx chains (Thumb, Index, Middle, Ring, Pinky) anchored to
    each hand's parent ``wrist`` and ``hand`` landmarks in ``ctx.existing_landmarks``.

    Works automatically on any template (humanoid, centaur, multi-armed hybrid) that
    attaches ``hand_fingers_l`` / ``hand_fingers_r``.
    """

    profile = "hand_fingers"
    priority = 60

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        if not ctx.detect_fingers:
            return {}

        from ..auto_rig import _detect_hand_fingers

        H = float(ctx.height_mm)
        sym_x = float(ctx.symmetry_center)
        ax_i = int(ctx.symmetry_axis)
        facing_sign = float(ctx.metadata.get("facing_sign_y", -1.0))

        # Discover unique (hand_pin, wrist_pin, side, prefix) groups from template graph
        hand_groups: Set[Tuple[str, str, str, str]] = set()
        tpl = ctx.template
        for nkey in ctx.target_nodes:
            nd = tpl.nodes.get(nkey)
            if nd is None or not nd.metadata.get("is_finger") or int(nd.metadata.get("finger_index", -1)) != 0:
                continue
            parents = tpl.parents_of(nkey)
            if not parents:
                continue
            hand_pin = parents[0]
            wrist_parents = tpl.parents_of(hand_pin)
            wrist_pin = wrist_parents[0] if wrist_parents else hand_pin
            side = nd.side or ("l" if nkey.endswith("_l") else ("r" if nkey.endswith("_r") else "l"))
            # Detect optional prefix before "finger_"
            idx_f = nkey.find("finger_")
            prefix = nkey[:idx_f] if idx_f > 0 else ""
            hand_groups.add((hand_pin, wrist_pin, side, prefix))

        # Fallback if invoked via composite detector without explicit finger nodes in target_nodes
        if not hand_groups and "wrist_l" in ctx.existing_landmarks and "hand_l" in ctx.existing_landmarks:
            hand_groups.add(("hand_l", "wrist_l", "l", ""))

        out: Dict[str, np.ndarray] = {}
        processed_left_prefixes: Set[str] = set()

        # Process left-side hands first and mirror to right when right hand is symmetrical
        for hand_pin, wrist_pin, side, prefix in sorted(hand_groups, key=lambda t: (t[2] != "l", t[3], t[0])):
            if side == "r" and prefix in processed_left_prefixes:
                continue
            wrist_pos = ctx.existing_landmarks.get(wrist_pin)
            hand_pos = ctx.existing_landmarks.get(hand_pin)
            if wrist_pos is None or hand_pos is None:
                continue
            wrist_arr = np.asarray(wrist_pos, dtype=np.float64).reshape(3)
            hand_arr = np.asarray(hand_pos, dtype=np.float64).reshape(3)
            if float(np.linalg.norm(hand_arr - wrist_arr)) <= 0.005 * H:
                continue

            try:
                f_map = _detect_hand_fingers(
                    ctx.primary_mesh,
                    ctx.all_v,
                    wrist_arr,
                    hand_arr,
                    height_mm=H,
                    facing_sign=facing_sign,
                )
            except Exception:
                continue

            for fname, jpts in (f_map or {}).items():
                f_low = fname.lower()
                for idx_j, pt in enumerate(jpts):
                    p_arr = np.asarray(pt, dtype=np.float64).reshape(3)
                    out[f"{prefix}finger_{f_low}_{idx_j}_{side}"] = p_arr
                    if side == "l":
                        mir = p_arr.copy()
                        mir[ax_i] = 2.0 * sym_x - mir[ax_i]
                        out[f"{prefix}finger_{f_low}_{idx_j}_r"] = mir

            if side == "l":
                processed_left_prefixes.add(prefix)

        return out
