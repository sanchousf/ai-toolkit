"""
Collaborative Guide-Pin Auto-Rigging Engine (100% Pure NumPy/SciPy/Trimesh).

Provides an inspectable, editable 2-stage workflow shared by artists (in the 3D viewer)
and AI agents (via Python API and CollabBridge):
  1. ``RigGuideSet.auto_detect(mesh)`` -> places ~18 high-level landmark Guide Pins
     (Pelvis, Spine, Chest, Neck, Chin, Head_Top, Shoulder/Elbow/Wrist/Hand L&R,
     Hip/Knee/Ankle/Toe L&R, optional Eyes & 5-finger chains).
     Artists or agents can drag/edit any Guide Pin with optional L<->R mirroring.
  2. ``build_rig_from_guides(mesh, guides, weight_method="voxel"|"heat"|"geodesic")`` ->
     fits a full hierarchical Bone skeleton, orients all limb & digit hinges cleanly,
     mirrors L->R, binds DQS skin weights, and runs ``verify_rig``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from ..analysis.anatomy import (
    RigVerificationReport,
    _collect_meshes_and_bones,
    scan_sections,
    verify_rig,
)
from ..analysis.slice import slice_center
from ..geometry.bone import Bone
from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..geometry.skinning import SkinBinding, compute_bone_weights


STANDARD_GUIDE_PINS: Tuple[str, ...] = (
    "pelvis",
    "spine",
    "chest",
    "neck",
    "chin",
    "head_top",
    "jaw",
    "jaw_tip",
    "mouth_l",
    "mouth_r",
    "shoulder_l",
    "elbow_l",
    "wrist_l",
    "hand_l",
    "shoulder_r",
    "elbow_r",
    "wrist_r",
    "hand_r",
    "hip_l",
    "knee_l",
    "ankle_l",
    "toe_l",
    "hip_r",
    "knee_r",
    "ankle_r",
    "toe_r",
)


STANDARD_GUIDE_EDGES: Tuple[Tuple[str, str], ...] = (
    ("pelvis", "spine"),
    ("spine", "chest"),
    ("chest", "neck"),
    ("neck", "chin"),
    ("chin", "head_top"),
    ("chin", "jaw"),
    ("jaw", "jaw_tip"),
    ("jaw_tip", "mouth_l"),
    ("jaw_tip", "mouth_r"),
    ("chest", "shoulder_l"),
    ("shoulder_l", "elbow_l"),
    ("elbow_l", "wrist_l"),
    ("wrist_l", "hand_l"),
    ("chest", "shoulder_r"),
    ("shoulder_r", "elbow_r"),
    ("elbow_r", "wrist_r"),
    ("wrist_r", "hand_r"),
    ("pelvis", "hip_l"),
    ("hip_l", "knee_l"),
    ("knee_l", "ankle_l"),
    ("ankle_l", "toe_l"),
    ("pelvis", "hip_r"),
    ("hip_r", "knee_r"),
    ("knee_r", "ankle_r"),
    ("ankle_r", "toe_r"),
)


def _mirror_pin_name(name: str) -> Optional[str]:
    low = str(name or "").strip().lower()
    if low.endswith("_l"):
        return low[:-2] + "_r"
    if low.endswith("_r"):
        return low[:-2] + "_l"
    return None


def _combine_mesh_geometry(mesh_or_group: Any) -> Tuple[List[MeshObject], np.ndarray, np.ndarray]:
    meshes, _ = _collect_meshes_and_bones(mesh_or_group)
    if not meshes and isinstance(mesh_or_group, MeshObject):
        meshes = [mesh_or_group]
    v_list, f_list = [], []
    offset = 0
    for m in meshes:
        mv = np.asarray(m.get_vertices(), dtype=np.float64)
        mf = np.asarray(m.get_faces(), dtype=np.int32)
        if len(mv) > 0:
            v_list.append(mv)
            if len(mf) > 0:
                f_list.append(mf + offset)
            offset += len(mv)
    if not v_list:
        return meshes, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)
    all_v = np.vstack(v_list)
    all_f = np.vstack(f_list) if f_list else np.empty((0, 3), dtype=np.int32)
    return meshes, all_v, all_f


def _snap_to_slice_center(mesh: Any, pt: Sequence[float], normal: Union[str, Sequence[float]] = "Z") -> np.ndarray:
    p = np.asarray(pt, dtype=np.float64).reshape(3)
    try:
        res = slice_center(mesh, p, normal)
        if res is not None and res.centroid is not None:
            c = np.asarray(res.centroid, dtype=np.float64).reshape(3)
            if np.all(np.isfinite(c)):
                return c
    except Exception:
        pass
    return p


@dataclass
class RigGuideSet:
    """
    Editable set of named 3D landmark Guide Pins (e.g. ``shoulder_l``, ``elbow_l``,
    ``wrist_l``, ``hip_l``, ``knee_l``, ``ankle_l``, ``pelvis``, ``neck``, ``head_top``)
    shared between interactive viewport editing and AI agent CollabBridge automation.
    """

    pins: Dict[str, List[float]] = field(default_factory=dict)
    symmetry_axis: int = 0
    symmetry_center: float = 0.0
    fingers_l: Dict[str, List[List[float]]] = field(default_factory=dict)
    fingers_r: Dict[str, List[List[float]]] = field(default_factory=dict)
    custom_edges: List[Tuple[str, str]] = field(default_factory=list)
    removed_edges: List[Tuple[str, str]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def _parse_finger_pin_key(name: str) -> Optional[Tuple[str, int, str]]:
        """Parse ``finger_<Name>_<idx>_<l|r>`` (e.g. ``finger_Index_0_l``) -> ``('Index', 0, 'l')``."""
        raw = str(name).strip()
        low = raw.lower()
        if not low.startswith("finger_"):
            return None
        parts = raw.split("_")
        if len(parts) != 4:
            return None
        side = parts[3].lower()
        if side not in ("l", "r"):
            return None
        try:
            idx = int(parts[2])
        except ValueError:
            return None
        fname = parts[1].capitalize()
        return fname, idx, side

    def iter_all_pins(self) -> List[Tuple[str, np.ndarray]]:
        """Return ``(pin_name, xyz)`` for all body pins AND all finger joint pins."""
        out: List[Tuple[str, np.ndarray]] = [
            (k, np.asarray(v, dtype=np.float64).reshape(3))
            for k, v in self.pins.items()
        ]
        for side_char, fdict in (("l", self.fingers_l), ("r", self.fingers_r)):
            for fname, jpts in (fdict or {}).items():
                for idx, pt in enumerate(jpts):
                    out.append((f"finger_{fname}_{idx}_{side_char}", np.asarray(pt, dtype=np.float64).reshape(3)))
        return out

    def get_pin(self, name: str) -> Optional[np.ndarray]:
        fp = self._parse_finger_pin_key(name)
        if fp is not None:
            fname, idx, side = fp
            fdict = self.fingers_l if side == "l" else self.fingers_r
            jpts = fdict.get(fname)
            if jpts is not None and 0 <= idx < len(jpts):
                return np.asarray(jpts[idx], dtype=np.float64).reshape(3)
            return None
        key = str(name).strip().lower()
        val = self.pins.get(key)
        return np.asarray(val, dtype=np.float64).reshape(3) if val is not None else None

    def set_pin(
        self,
        name: str,
        point: Sequence[float],
        *,
        mirror: bool = True,
        snap_mesh: Optional[Any] = None,
        snap_axis: Union[str, Sequence[float]] = "Z",
    ) -> np.ndarray:
        """Set a body or finger guide pin position (optionally snapping inside ``snap_mesh`` and mirroring L<->R)."""
        pt = np.asarray(point, dtype=np.float64).reshape(3)
        if snap_mesh is not None:
            pt = _snap_to_slice_center(snap_mesh, pt, snap_axis)
        rounded = [round(float(x), 4) for x in pt]

        fp = self._parse_finger_pin_key(name)
        if fp is not None:
            fname, idx, side = fp
            fdict = self.fingers_l if side == "l" else self.fingers_r
            if fname in fdict and 0 <= idx < len(fdict[fname]):
                fdict[fname][idx] = rounded
            if mirror:
                opp_dict = self.fingers_r if side == "l" else self.fingers_l
                if fname in opp_dict and 0 <= idx < len(opp_dict[fname]):
                    mir = pt.copy()
                    mir[int(self.symmetry_axis)] = 2.0 * float(self.symmetry_center) - mir[int(self.symmetry_axis)]
                    opp_dict[fname][idx] = [round(float(x), 4) for x in mir]
            return pt

        key = str(name).strip().lower()
        self.pins[key] = rounded

        if mirror:
            opp = _mirror_pin_name(key)
            if opp is not None:
                mir = pt.copy()
                mir[int(self.symmetry_axis)] = 2.0 * float(self.symmetry_center) - mir[int(self.symmetry_axis)]
                self.pins[opp] = [round(float(x), 4) for x in mir]
        return pt

    def mirror_left_to_right(self) -> None:
        """Mirror all ``*_l`` pins and ``fingers_l`` onto ``*_r`` across ``symmetry_axis``."""
        ax = int(self.symmetry_axis)
        c = float(self.symmetry_center)
        for k, v in list(self.pins.items()):
            if k.endswith("_l"):
                mir = list(v)
                mir[ax] = round(2.0 * c - float(mir[ax]), 4)
                self.pins[k[:-2] + "_r"] = mir
        if self.fingers_l:
            self.fingers_r = {}
            for fname, pts in self.fingers_l.items():
                mir_pts = []
                for p in pts:
                    mp = [float(x) for x in p]
                    mp[ax] = round(2.0 * c - mp[ax], 4)
                    mir_pts.append([round(x, 4) for x in mp])
                self.fingers_r[fname] = mir_pts

    def get_all_edges(self) -> List[Tuple[str, str]]:
        """Return all active ``(parent_pin, child_pin)`` preview/skeleton edges (including fingers under hand_l/hand_r)."""
        removed = {(str(a).lower(), str(b).lower()) for a, b in self.removed_edges}
        edges: List[Tuple[str, str]] = []
        seen = set()

        def _has_pin(k: str) -> bool:
            return k in self.pins or self.get_pin(k) is not None

        for a, b in STANDARD_GUIDE_EDGES:
            if (a, b) not in removed and a in self.pins and b in self.pins:
                edges.append((a, b))
                seen.add((a, b))

        # Attach 5-finger chains directly under hand_l / hand_r as part of the unified guide skeleton
        for side_char, fdict in (("l", self.fingers_l), ("r", self.fingers_r)):
            hand_key = f"hand_{side_char}"
            for fname, jpts in (fdict or {}).items():
                if not jpts:
                    continue
                first_fk = f"finger_{fname}_0_{side_char}"
                if hand_key in self.pins and (hand_key, first_fk.lower()) not in removed:
                    if (hand_key, first_fk) not in seen:
                        edges.append((hand_key, first_fk))
                        seen.add((hand_key, first_fk))
                for k in range(len(jpts) - 1):
                    fa = f"finger_{fname}_{k}_{side_char}"
                    fb = f"finger_{fname}_{k + 1}_{side_char}"
                    if (fa.lower(), fb.lower()) not in removed and (fa, fb) not in seen:
                        edges.append((fa, fb))
                        seen.add((fa, fb))

        for a, b in self.custom_edges:
            a_k = str(a).strip()
            b_k = str(b).strip()
            a_norm = a_k if self._parse_finger_pin_key(a_k) is not None else a_k.lower()
            b_norm = b_k if self._parse_finger_pin_key(b_k) is not None else b_k.lower()
            if (a_norm, b_norm) not in seen and _has_pin(a_norm) and _has_pin(b_norm):
                edges.append((a_norm, b_norm))
                seen.add((a_norm, b_norm))
        return edges

    def _next_custom_pin_name(self, anchor: str, relation: str, side_suffix: str = "") -> str:
        """Generate a unique readable custom pin name preserving optional ``_l``/``_r`` suffix."""
        base = str(anchor).strip().lower()
        if base.endswith("_l") or base.endswith("_r"):
            base = base[:-2]
        # Avoid stacking _child_1_child_1 -> reuse stem + increment index
        for tag in (f"_{relation}_", "_child_", "_parent_"):
            if tag in base:
                stem, tail = base.rsplit(tag, 1)
                if tail.isdigit():
                    base = stem
                    break
        idx = 1
        while True:
            cand = f"{base}_{relation}_{idx}{side_suffix}"
            if cand not in self.pins:
                if side_suffix in ("_l", "_r"):
                    opp = f"{base}_{relation}_{idx}{'_r' if side_suffix == '_l' else '_l'}"
                    if opp in self.pins:
                        idx += 1
                        continue
                return cand
            idx += 1

    def _mirror_point(self, pt: np.ndarray) -> np.ndarray:
        mir = np.asarray(pt, dtype=np.float64).reshape(3).copy()
        ax = int(self.symmetry_axis)
        mir[ax] = 2.0 * float(self.symmetry_center) - mir[ax]
        return mir

    def add_child_pin(
        self,
        parent_name: str,
        point: Sequence[float],
        *,
        name: Optional[str] = None,
        mirror: bool = False,
        snap_mesh: Optional[Any] = None,
        snap_axis: Union[str, Sequence[float]] = "Z",
    ) -> List[str]:
        """
        Add a new child Guide Pin linked from ``parent_name`` at ``point``.

        When ``mirror=True``:
          - If ``parent_name`` has an L/R mirror pair, also adds the mirrored child under the opposite parent.
          - If ``parent_name`` is a midline pin and ``point`` is off-center (>1 mm from symmetry plane),
            adds a mirrored ``_l``/``_r`` pair under the same midline parent.

        Returns the list of created pin names (``[primary]`` or ``[primary, mirrored]``).
        """
        pkey = str(parent_name).strip()
        if self._parse_finger_pin_key(pkey) is None:
            pkey = pkey.lower()
        if self.get_pin(pkey) is None:
            raise KeyError(f"Parent guide pin '{parent_name}' not found.")

        pt = np.asarray(point, dtype=np.float64).reshape(3)
        if snap_mesh is not None:
            pt = _snap_to_slice_center(snap_mesh, pt, snap_axis)

        opp_parent = _mirror_pin_name(pkey)
        ax = int(self.symmetry_axis)
        off_center = abs(float(pt[ax]) - float(self.symmetry_center)) > 1.0

        side_suffix = ""
        if pkey.endswith("_l"):
            side_suffix = "_l"
        elif pkey.endswith("_r"):
            side_suffix = "_r"
        elif mirror and off_center:
            side_suffix = "_l" if float(pt[ax]) >= float(self.symmetry_center) else "_r"

        if name is not None:
            new_name = str(name).strip().lower()
        else:
            new_name = self._next_custom_pin_name(pkey, "child", side_suffix=side_suffix)

        self.pins[new_name] = [round(float(x), 4) for x in pt]
        if (pkey, new_name) not in self.custom_edges:
            self.custom_edges.append((pkey, new_name))
        created = [new_name]

        if mirror:
            opp_name = _mirror_pin_name(new_name)
            target_opp_parent = opp_parent if (opp_parent and opp_parent in self.pins) else (pkey if off_center else None)
            if opp_name is not None and target_opp_parent is not None:
                mir_pt = self._mirror_point(pt)
                self.pins[opp_name] = [round(float(x), 4) for x in mir_pt]
                if (target_opp_parent, opp_name) not in self.custom_edges:
                    self.custom_edges.append((target_opp_parent, opp_name))
                created.append(opp_name)

        return created

    def add_parent_pin(
        self,
        child_name: str,
        point: Sequence[float],
        *,
        name: Optional[str] = None,
        mirror: bool = False,
        snap_mesh: Optional[Any] = None,
        snap_axis: Union[str, Sequence[float]] = "Z",
    ) -> List[str]:
        """
        Add a new parent Guide Pin above ``child_name`` at ``point``.

        If ``child_name`` already has a parent edge ``(old_parent, child_name)``, the new pin
        is cleanly inserted in between (``old_parent -> new_pin -> child_name``).
        Otherwise ``(new_pin, child_name)`` is added as a new root link above ``child_name``.

        Returns the list of created pin names (``[primary]`` or ``[primary, mirrored]``).
        """
        ckey = str(child_name).strip()
        if self._parse_finger_pin_key(ckey) is None:
            ckey = ckey.lower()
        if self.get_pin(ckey) is None:
            raise KeyError(f"Child guide pin '{child_name}' not found.")

        pt = np.asarray(point, dtype=np.float64).reshape(3)
        if snap_mesh is not None:
            pt = _snap_to_slice_center(snap_mesh, pt, snap_axis)

        side_suffix = "_l" if ckey.endswith("_l") else ("_r" if ckey.endswith("_r") else "")
        if name is not None:
            new_name = str(name).strip().lower()
        else:
            new_name = self._next_custom_pin_name(ckey, "parent", side_suffix=side_suffix)

        def _insert_above(target_child: str, parent_pin_name: str, pos: np.ndarray) -> None:
            self.pins[parent_pin_name] = [round(float(x), 4) for x in pos]
            # Find any existing incoming parent edge(s) into target_child
            old_parents: List[str] = []
            for a, b in list(self.get_all_edges()):
                if b == target_child:
                    old_parents.append(a)
                    if (a, b) in self.custom_edges:
                        self.custom_edges.remove((a, b))
                    elif (a, b) in STANDARD_GUIDE_EDGES and (a, b) not in self.removed_edges:
                        self.removed_edges.append((a, b))
            for op in old_parents:
                if (op, parent_pin_name) not in self.custom_edges:
                    self.custom_edges.append((op, parent_pin_name))
            if (parent_pin_name, target_child) not in self.custom_edges:
                self.custom_edges.append((parent_pin_name, target_child))

        _insert_above(ckey, new_name, pt)
        created = [new_name]

        if mirror:
            opp_child = _mirror_pin_name(ckey)
            opp_new = _mirror_pin_name(new_name)
            if opp_child and opp_child in self.pins and opp_new:
                _insert_above(opp_child, opp_new, self._mirror_point(pt))
                created.append(opp_new)

        return created

    def remove_pin(
        self,
        pin_name: str,
        *,
        mirror: bool = False,
        recursive: bool = False,
    ) -> List[str]:
        """
        Remove a body, custom, or finger Guide Pin from this ``RigGuideSet``.

        - For a finger pin (``finger_<Name>_<idx>_<l|r>``): truncates that finger from
          ``idx`` onward (or removes the finger entirely if ``idx == 0`` or ``recursive=True``).
        - For a body/custom pin: if ``recursive=True``, removes the pin and all descendants;
          otherwise removes just that pin and reconnects its parent directly to its children.
        - When ``mirror=True``, also removes the opposite ``_l``/``_r`` counterpart.
        """
        removed_names: List[str] = []

        def _remove_one(target: str) -> None:
            fp = self._parse_finger_pin_key(target)
            if fp is not None:
                fname, idx, side = fp
                fdict = self.fingers_l if side == "l" else self.fingers_r
                jpts = fdict.get(fname)
                if not jpts or idx < 0 or idx >= len(jpts):
                    return
                if recursive or idx == 0:
                    for k in range(len(jpts)):
                        removed_names.append(f"finger_{fname}_{k}_{side}")
                    del fdict[fname]
                else:
                    for k in range(idx, len(jpts)):
                        removed_names.append(f"finger_{fname}_{k}_{side}")
                    fdict[fname] = jpts[:idx]
                return

            key = str(target).strip().lower()
            if key not in self.pins:
                return

            all_edges = self.get_all_edges()
            children_map: Dict[str, List[str]] = {}
            parent_map: Dict[str, List[str]] = {}
            for a, b in all_edges:
                children_map.setdefault(a, []).append(b)
                parent_map.setdefault(b, []).append(a)

            if recursive:
                # BFS all descendants (body/custom + any attached finger pins)
                to_drop: List[str] = []
                queue = [key]
                seen = {key}
                while queue:
                    cur = queue.pop(0)
                    to_drop.append(cur)
                    for ch in children_map.get(cur, []):
                        if ch not in seen:
                            seen.add(ch)
                            queue.append(ch)
                drop_set = set(to_drop)
                for dn in to_drop:
                    fp_d = self._parse_finger_pin_key(dn)
                    if fp_d is not None:
                        f_n, _, f_s = fp_d
                        fd = self.fingers_l if f_s == "l" else self.fingers_r
                        fd.pop(f_n, None)
                    elif dn in self.pins:
                        del self.pins[dn]
                    removed_names.append(dn)
                self.custom_edges = [
                    (a, b) for a, b in self.custom_edges
                    if str(a).lower() not in drop_set and str(b).lower() not in drop_set
                ]
                return

            # Single-pin removal: reconnect parent -> children so limb chains stay intact
            parents = [p for p in parent_map.get(key, []) if p != key]
            children = [c for c in children_map.get(key, []) if c != key]
            del self.pins[key]
            removed_names.append(key)
            self.custom_edges = [
                (a, b) for a, b in self.custom_edges
                if str(a).lower() != key and str(b).lower() != key
            ]
            for a, b in STANDARD_GUIDE_EDGES:
                if (a == key or b == key) and (a, b) not in self.removed_edges:
                    self.removed_edges.append((a, b))
            if parents:
                p0 = parents[0]
                for ch in children:
                    if (p0, ch) not in self.custom_edges and self.get_pin(p0) is not None and self.get_pin(ch) is not None:
                        self.custom_edges.append((p0, ch))

        _remove_one(pin_name)
        if mirror:
            opp = _mirror_pin_name(pin_name)
            if opp is not None and opp.lower() != str(pin_name).strip().lower():
                # Preserve finger name capitalization for finger_* keys
                fp = self._parse_finger_pin_key(pin_name)
                if fp is not None:
                    fname, idx, side = fp
                    opp = f"finger_{fname}_{idx}_{'r' if side == 'l' else 'l'}"
                _remove_one(opp)

        return removed_names

    def copy_subtree(self, root_pin: str) -> Dict[str, Any]:
        """
        Copy the guide-pin hierarchy rooted at ``root_pin`` into a portable clipboard dict.

        Stores each descendant's offset relative to ``root_pin`` (including attached finger chains
        under ``hand_l`` / ``hand_r``) plus ``root_pin``'s offset from its original parent so
        pasting onto a new parent preserves limb and hand proportions.
        """
        rkey = str(root_pin).strip()
        if self._parse_finger_pin_key(rkey) is None:
            rkey = rkey.lower()
        root_pos = self.get_pin(rkey)
        if root_pos is None:
            raise KeyError(f"Guide pin '{root_pin}' not found.")

        all_edges = self.get_all_edges()
        children_map: Dict[str, List[str]] = {}
        parent_map: Dict[str, str] = {}
        for a, b in all_edges:
            children_map.setdefault(a, []).append(b)
            parent_map.setdefault(b, a)

        orig_parent = parent_map.get(rkey)
        orig_parent_pos = self.get_pin(orig_parent) if orig_parent is not None else None
        if orig_parent_pos is not None:
            parent_offset = root_pos - orig_parent_pos
        else:
            parent_offset = np.zeros(3, dtype=np.float64)

        nodes: Dict[str, List[float]] = {}
        sub_edges: List[Tuple[str, str]] = []
        order: List[str] = []
        queue: List[str] = [rkey]
        visited = {rkey}
        while queue:
            cur = queue.pop(0)
            cur_pos = self.get_pin(cur)
            if cur_pos is None:
                continue
            order.append(cur)
            rel = cur_pos - root_pos
            nodes[cur] = [round(float(x), 4) for x in rel]
            for ch in children_map.get(cur, []):
                if ch not in visited and self.get_pin(ch) is not None:
                    visited.add(ch)
                    sub_edges.append((cur, ch))
                    queue.append(ch)

        return {
            "kind": "guide_subtree",
            "root": rkey,
            "parent_offset": [round(float(x), 4) for x in parent_offset],
            "order": order,
            "nodes": nodes,
            "edges": [[a, b] for a, b in sub_edges],
        }

    def paste_subtree(
        self,
        target_parent_pin: str,
        clipboard: Dict[str, Any],
        *,
        mirror: bool = False,
    ) -> List[str]:
        """
        Attach a copied guide-pin subtree as a child branch of ``target_parent_pin``.

        When ``mirror=True``, flips offsets across ``symmetry_axis`` and swaps ``_l``/``_r``
        suffixes on the newly created pin names. Returns the list of newly created pin names
        (starting with the pasted subtree root).
        """
        tkey = str(target_parent_pin).strip()
        if self._parse_finger_pin_key(tkey) is None:
            tkey = tkey.lower()
        target_pos = self.get_pin(tkey)
        if target_pos is None:
            raise KeyError(f"Target guide pin '{target_parent_pin}' not found.")
        if not isinstance(clipboard, dict) or clipboard.get("kind") != "guide_subtree":
            raise ValueError("Invalid guide subtree clipboard payload.")

        ax = int(self.symmetry_axis)
        parent_off = np.asarray(clipboard.get("parent_offset", [0.0, 0.0, 0.0]), dtype=np.float64).copy()
        if mirror:
            parent_off[ax] = -parent_off[ax]

        # If pasting a rootless pin (zero parent offset) or colliding directly with an existing pin,
        # nudge slightly so the newly attached branch is immediately visible and easy to grab.
        base_root_pos = target_pos + parent_off
        if float(np.linalg.norm(parent_off)) < 1e-3:
            base_root_pos = target_pos + np.array([10.0 * (-1.0 if mirror else 1.0), 0.0, -5.0], dtype=np.float64)
        else:
            for existing_pos in self.pins.values():
                if float(np.linalg.norm(base_root_pos - np.asarray(existing_pos, dtype=np.float64))) < 1.0:
                    base_root_pos = base_root_pos + np.array([0.0, 0.0, -10.0], dtype=np.float64)
                    break

        def _unique_copy_name(orig_name: str, copy_idx: int) -> str:
            low = str(orig_name).strip().lower()
            side = ""
            stem = low
            if low.endswith("_l"):
                stem, side = low[:-2], ("_r" if mirror else "_l")
            elif low.endswith("_r"):
                stem, side = low[:-2], ("_l" if mirror else "_r")
            return f"{stem}_copy{copy_idx}{side}"

        order: List[str] = list(clipboard.get("order") or clipboard.get("nodes", {}).keys())
        copy_idx = 1
        while any(_unique_copy_name(n, copy_idx) in self.pins for n in order):
            copy_idx += 1

        name_map: Dict[str, str] = {}
        created: List[str] = []
        nodes_rel = clipboard.get("nodes") or {}
        for orig_name in order:
            new_name = _unique_copy_name(orig_name, copy_idx)
            name_map[orig_name] = new_name
            name_map[orig_name.lower()] = new_name
            rel = np.asarray(nodes_rel[orig_name], dtype=np.float64).copy()
            if mirror:
                rel[ax] = -rel[ax]
            pos = base_root_pos + rel
            self.pins[new_name] = [round(float(x), 4) for x in pos]
            created.append(new_name)

        pasted_root = name_map[str(clipboard["root"])]
        if (tkey, pasted_root) not in self.custom_edges:
            self.custom_edges.append((tkey, pasted_root))
        for a, b in (clipboard.get("edges") or []):
            na = name_map.get(str(a)) or name_map.get(str(a).lower())
            nb = name_map.get(str(b)) or name_map.get(str(b).lower())
            if na and nb and (na, nb) not in self.custom_edges:
                self.custom_edges.append((na, nb))

        return created

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pins": {k: [round(float(x), 4) for x in v] for k, v in sorted(self.pins.items())},
            "symmetry_axis": int(self.symmetry_axis),
            "symmetry_center": round(float(self.symmetry_center), 4),
            "fingers_l": {k: [[round(float(x), 4) for x in p] for p in pts] for k, pts in self.fingers_l.items()},
            "fingers_r": {k: [[round(float(x), 4) for x in p] for p in pts] for k, pts in self.fingers_r.items()},
            "custom_edges": [[str(a), str(b)] for a, b in self.custom_edges],
            "removed_edges": [[str(a), str(b)] for a, b in self.removed_edges],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RigGuideSet:
        return cls(
            pins={str(k).lower(): [float(x) for x in v] for k, v in (data.get("pins") or {}).items()},
            symmetry_axis=int(data.get("symmetry_axis", 0)),
            symmetry_center=float(data.get("symmetry_center", 0.0)),
            fingers_l={str(k): [[float(x) for x in p] for p in pts] for k, pts in (data.get("fingers_l") or {}).items()},
            fingers_r={str(k): [[float(x) for x in p] for p in pts] for k, pts in (data.get("fingers_r") or {}).items()},
            custom_edges=[(str(e[0]).lower(), str(e[1]).lower()) for e in (data.get("custom_edges") or []) if len(e) == 2],
            removed_edges=[(str(e[0]).lower(), str(e[1]).lower()) for e in (data.get("removed_edges") or []) if len(e) == 2],
            metadata=dict(data.get("metadata") or {}),
        )

    @classmethod
    def auto_detect(
        cls,
        mesh_or_group: Any,
        *,
        symmetry_axis: int = 0,
        detect_fingers: bool = True,
        detect_eyes: bool = True,
        prefer_existing_skeleton: bool = True,
        fill_missing_guides: bool = False,
    ) -> RigGuideSet:
        """
        Automatically detect humanoid Guide Pins from a 3D character model.
        If the model already contains a skeleton and ``prefer_existing_skeleton=True``,
        Guide Pins mirror the existing skeleton 1:1 (or also fill in missing standard
        humanoid guides from the mesh when ``fill_missing_guides=True``).
        """
        return auto_detect_humanoid_guides(
            mesh_or_group,
            symmetry_axis=symmetry_axis,
            detect_fingers=detect_fingers,
            detect_eyes=detect_eyes,
            prefer_existing_skeleton=prefer_existing_skeleton,
            fill_missing_guides=fill_missing_guides,
        )


def _collect_existing_bones(root_obj: Any) -> List[Bone]:
    """Collect all unique Bone nodes anywhere under ``root_obj``."""
    bones: List[Bone] = []
    visited: set[int] = set()

    def _walk(node: Any) -> None:
        if node is None or id(node) in visited:
            return
        visited.add(id(node))
        if isinstance(node, Bone):
            bones.append(node)
        for ch in getattr(node, "children", []):
            _walk(ch)

    _walk(root_obj)
    return bones


def _extract_guides_from_skeleton(
    bones: Sequence[Bone],
    guides: RigGuideSet,
    *,
    detect_fingers: bool = True,
    exact_mode: bool = False,
) -> int:
    """
    Populate Guide Pins (and 5-finger joint chains + any extra custom bone chains such as
    tails, ears, or wings) from an existing skeleton onto ``guides``.
    Supports AI-Toolkit, Mixamo, Rigify/Blender, and Unity/Unreal naming.

    When ``exact_mode=True``, clears any pre-populated mesh-guessed pins first so the
    resulting ``RigGuideSet`` matches the existing skeleton 1:1 without inventing missing guides.
    Returns the number of pins populated from existing bones.
    """
    if len(bones) < 1:
        return 0

    if exact_mode:
        guides.pins.clear()
        guides.fingers_l.clear()
        guides.fingers_r.clear()
        guides.custom_edges.clear()
        guides.removed_edges.clear()

    def _norm(name: str) -> str:
        s = str(name).lower().strip()
        for prefix in ("mixamorig:", "mixamorig_", "bip01_", "bip001_", "def-", "def_", "jnt_", "bone_"):
            if s.startswith(prefix):
                s = s[len(prefix):]
        return s

    norm_bones = [(_norm(b.name), b) for b in bones]

    def _side_of(n: str) -> Optional[str]:
        if n.endswith(("_l", ".l", "-l", " left", "_left")) or n.startswith(("left", "l_", "l.")):
            return "l"
        if n.endswith(("_r", ".r", "-r", " right", "_right")) or n.startswith(("right", "r_", "r.")):
            return "r"
        return None

    def _strip_side(n: str) -> str:
        for suf in ("_left", "_right", " left", " right", "_l", "_r", ".l", ".r", "-l", "-r"):
            if n.endswith(suf):
                return n[: -len(suf)]
        for pre in ("left_", "right_", "left", "right", "l_", "r_", "l.", "r."):
            if n.startswith(pre) and len(n) > len(pre):
                return n[len(pre):]
        return n

    _AMBIGUOUS_EXACT_ONLY = {"leg", "arm", "hip", "hips", "root", "foot", "toe", "hand", "thorax", "abdomen", "ball"}

    def _find(tokens: Sequence[str], side: Optional[str] = None) -> Optional[Bone]:
        # 1. Exact stripped match (token priority first so 'chest' beats 'spineupper')
        for tok in tokens:
            for n, b in norm_bones:
                if side is not None and _side_of(n) != side:
                    continue
                if side is None and _side_of(n) is not None:
                    continue
                base = _strip_side(n).replace("_", "").replace("-", "").replace(".", "").replace(" ", "")
                if base == tok:
                    return b
        # 2. Substring match (only for unambiguous tokens so e.g. 'leg1coxa' or 'cephalothorax' stay intact)
        for tok in tokens:
            if tok in _AMBIGUOUS_EXACT_ONLY:
                continue
            for n, b in norm_bones:
                if side is not None and _side_of(n) != side:
                    continue
                if side is None and _side_of(n) is not None:
                    continue
                base = _strip_side(n).replace("_", "").replace("-", "").replace(".", "").replace(" ", "")
                if tok in base:
                    return b
        return None

    count = 0
    mapped_bone_to_pin: Dict[int, str] = {}
    finger_bone_ids: set[int] = set()

    def _put(pin_name: str, pt: Sequence[float], bone_obj: Optional[Bone] = None) -> None:
        nonlocal count
        guides.set_pin(pin_name, pt, mirror=False)
        if bone_obj is not None:
            mapped_bone_to_pin[id(bone_obj)] = pin_name
        count += 1

    # Midline
    b_pelvis = _find(("pelvis", "hips", "hip", "root"))
    b_spine = _find(("spinelower", "spine1", "spine"))
    if b_spine is None and b_pelvis is not None:
        b_spine = _find(("abdomen",))
    b_chest = _find(("chest", "spine2", "spineupper", "upperchest", "thorax"))
    b_neck = _find(("neck", "neck1"))
    b_head = _find(("head",))
    b_jaw = _find(("jaw", "mandible", "chin"))

    if b_pelvis is not None:
        _put("pelvis", b_pelvis.world_head, b_pelvis)
    if b_spine is not None:
        _put("spine", b_spine.world_head, b_spine)
    elif b_pelvis is not None and not exact_mode:
        _put("spine", b_pelvis.world_tail)
    if b_chest is not None:
        _put("chest", b_chest.world_head, b_chest)
    elif b_spine is not None and not exact_mode:
        _put("chest", b_spine.world_tail)
    if b_neck is not None:
        _put("neck", b_neck.world_head, b_neck)
    elif b_chest is not None and not exact_mode:
        _put("neck", b_chest.world_tail)
    if b_head is not None:
        _put("chin", b_head.world_head, b_head)
        _put("head_top", b_head.world_tail, b_head)
    if b_jaw is not None:
        _put("jaw", b_jaw.world_head, b_jaw)
        _put("jaw_tip", b_jaw.world_tail, b_jaw)

    # Bilateral limbs + eyes
    for s in ("l", "r"):
        b_clav = _find(("clavicle", "collar", "shoulder"), side=s)
        b_uarm = _find(("upperarm", "arm", "humerus"), side=s)
        b_farm = _find(("forearm", "lowerarm", "elbow"), side=s)
        b_hand = _find(("hand", "wrist"), side=s)
        b_thigh = _find(("thigh", "upleg", "upperleg", "hip"), side=s)
        b_shin = _find(("shin", "lowerleg", "calf", "leg", "knee"), side=s)
        b_foot = _find(("foot", "ankle"), side=s)
        b_toe = _find(("toe", "toebase", "ball"), side=s)
        b_eye = _find(("eye", "eyeball"), side=s)
        b_mouth = _find(("mouth", "lip", "mouthcorner"), side=s)

        if b_clav is not None:
            _put(f"clavicle_{s}", b_clav.world_head, b_clav)
        if b_uarm is not None:
            _put(f"shoulder_{s}", b_uarm.world_head, b_uarm)
        elif b_clav is not None:
            _put(f"shoulder_{s}", b_clav.world_tail, b_clav)

        if b_farm is not None:
            _put(f"elbow_{s}", b_farm.world_head, b_farm)
        elif b_uarm is not None:
            _put(f"elbow_{s}", b_uarm.world_tail)

        if b_hand is not None:
            _put(f"wrist_{s}", b_hand.world_head, b_hand)
            if not exact_mode and detect_fingers and not b_hand.child_bones:
                # Leaf Hand bone spans wrist -> fingertips; place palm pin at ~40% so missing fingers radiate forward
                h_head = np.asarray(b_hand.world_head, dtype=np.float64)
                h_tail = np.asarray(b_hand.world_tail, dtype=np.float64)
                _put(f"hand_{s}", h_head + 0.40 * (h_tail - h_head), b_hand)
            else:
                _put(f"hand_{s}", b_hand.world_tail, b_hand)
        elif b_farm is not None:
            _put(f"wrist_{s}", b_farm.world_tail)

        if b_thigh is not None:
            _put(f"hip_{s}", b_thigh.world_head, b_thigh)
        if b_shin is not None:
            _put(f"knee_{s}", b_shin.world_head, b_shin)
        elif b_thigh is not None:
            _put(f"knee_{s}", b_thigh.world_tail)
        if b_foot is not None:
            _put(f"ankle_{s}", b_foot.world_head, b_foot)
            _put(
                f"toe_{s}",
                b_toe.world_tail if b_toe is not None else b_foot.world_tail,
                b_toe if b_toe is not None else b_foot,
            )
        elif b_shin is not None:
            _put(f"ankle_{s}", b_shin.world_tail)

        if b_eye is not None:
            _put(f"eye_{s}", b_eye.world_head, b_eye)
        if b_mouth is not None:
            _put(f"mouth_{s}", b_mouth.world_head, b_mouth)

    # Finger chains (Thumb, Index, Middle, Ring, Pinky; 3 phalanges -> 4 joint pins each)
    if detect_fingers:
        finger_aliases = {
            "Thumb": ("thumb",),
            "Index": ("index",),
            "Middle": ("middle",),
            "Ring": ("ring",),
            "Pinky": ("pinky", "little"),
        }
        for s in ("l", "r"):
            f_out: Dict[str, List[List[float]]] = {}
            for fname, aliases in finger_aliases.items():
                seg_bones: List[Tuple[int, Bone]] = []
                for n, b in norm_bones:
                    if _side_of(n) != s:
                        continue
                    base = _strip_side(n).replace("_", "").replace("-", "").replace(".", "").replace(" ", "")
                    if any(al in base for al in aliases):
                        # Extract phalanx index (1, 2, 3 or proximal/intermediate/distal)
                        idx = 1
                        if "3" in base or "distal" in base or "tip" in base:
                            idx = 3
                        elif "2" in base or "inter" in base or "mid" in base:
                            idx = 2
                        elif "1" in base or "prox" in base or "meta" in base:
                            idx = 1
                        seg_bones.append((idx, b))
                if not seg_bones:
                    continue
                seg_bones.sort(key=lambda item: item[0])
                ordered = [b for _, b in seg_bones[:3]]
                for fb in ordered:
                    finger_bone_ids.add(id(fb))
                if len(ordered) == 3:
                    pts = [ordered[0].world_head, ordered[1].world_head, ordered[2].world_head, ordered[2].world_tail]
                elif len(ordered) == 2:
                    p0, p1, p3 = ordered[0].world_head, ordered[1].world_head, ordered[1].world_tail
                    pts = [p0, p1, 0.5 * (p1 + p3), p3]
                else:
                    p0, p3 = ordered[0].world_head, ordered[0].world_tail
                    pts = [p0, p0 + 0.44 * (p3 - p0), p0 + 0.76 * (p3 - p0), p3]
                f_out[fname] = [[round(float(x), 4) for x in p] for p in pts]
                count += len(pts)
            if f_out:
                if s == "l":
                    guides.fingers_l = f_out
                else:
                    guides.fingers_r = f_out

    # Extract any extra non-standard bones (e.g. Tail_01..04, Ear_L/R, Spine_Upper, wings)
    # preserving exact bone hierarchy and leaf tips!
    extra_bones = [
        b for b in bones
        if id(b) not in mapped_bone_to_pin and id(b) not in finger_bone_ids
    ]
    if extra_bones:
        # Order parent-before-child via depth from root
        def _depth(bn: Bone) -> int:
            d = 0
            cur = bn.parent_bone
            while cur is not None and d < 64:
                d += 1
                cur = cur.parent_bone
            return d

        extra_bones.sort(key=_depth)
        for eb in extra_bones:
            pname = str(eb.name).strip().lower().replace(" ", "_")
            if not pname:
                continue
            if pname in guides.pins:
                idx = 1
                while f"{pname}_{idx}" in guides.pins:
                    idx += 1
                pname = f"{pname}_{idx}"

            parent_b = eb.parent_bone
            parent_pin = mapped_bone_to_pin.get(id(parent_b)) if parent_b is not None else None

            _put(pname, eb.world_head, eb)
            if parent_pin is not None and (parent_pin, pname) not in guides.custom_edges:
                guides.custom_edges.append((parent_pin, pname))

            # If this extra bone has no child bones (leaf bone like Tail_04 or Ear_L), add its tip pin too
            if not eb.child_bones:
                if float(np.linalg.norm(np.asarray(eb.world_tail) - np.asarray(eb.world_head))) > 1e-3:
                    tip_name = f"{pname}_tip"
                    if pname.endswith("_l"):
                        tip_name = f"{pname[:-2]}_tip_l"
                    elif pname.endswith("_r"):
                        tip_name = f"{pname[:-2]}_tip_r"
                    _put(tip_name, eb.world_tail)
                    if (pname, tip_name) not in guides.custom_edges:
                        guides.custom_edges.append((pname, tip_name))

    # Always mirror the existing skeleton's exact parent -> child edge topology
    # (for humanoids, spiders, chimeras, etc.) so every bone — known or unknown — is preserved 1:1.
    bone_head_pin: Dict[int, str] = dict(mapped_bone_to_pin)
    if b_head is not None and "chin" in guides.pins:
        bone_head_pin[id(b_head)] = "chin"
    if b_jaw is not None and "jaw" in guides.pins:
        bone_head_pin[id(b_jaw)] = "jaw"
    for s in ("l", "r"):
        b_hand_s = _find(("hand", "wrist"), side=s)
        if b_hand_s is not None and f"wrist_{s}" in guides.pins:
            bone_head_pin[id(b_hand_s)] = f"wrist_{s}"

    exact_edges: List[Tuple[str, str]] = []
    exact_set: set[Tuple[str, str]] = set()
    skeleton_pins: set[str] = set()

    def _add_exact(a: str, b: str) -> None:
        if a and b and a != b and a in guides.pins and b in guides.pins and (a, b) not in exact_set:
            exact_edges.append((a, b))
            exact_set.add((a, b))
            skeleton_pins.add(a)
            skeleton_pins.add(b)

    for b in bones:
        if id(b) in finger_bone_ids:
            continue
        cur_pin = bone_head_pin.get(id(b))
        if cur_pin is None:
            continue
        skeleton_pins.add(cur_pin)
        p_b = b.parent_bone
        if p_b is not None:
            p_pin = bone_head_pin.get(id(p_b))
            if p_pin is not None:
                _add_exact(p_pin, cur_pin)

    # Keep leaf tip edges (head_top, jaw_tip, hand_l/r, toe_l/r, and extra bone tips)
    if b_head is not None:
        _add_exact("chin", "head_top")
    if b_jaw is not None:
        _add_exact("jaw", "jaw_tip")
    for s in ("l", "r"):
        b_hand_s = _find(("hand", "wrist"), side=s)
        if b_hand_s is not None:
            _add_exact(f"wrist_{s}", f"hand_{s}")
        b_foot_s = _find(("foot", "ankle"), side=s)
        if b_foot_s is not None:
            _add_exact(f"ankle_{s}", f"toe_{s}")
    for a, b in list(guides.custom_edges):
        if b.endswith("_tip") or b.endswith("_tip_l") or b.endswith("_tip_r"):
            _add_exact(a, b)

    if exact_mode:
        # Suppress any standard edges that aren't in the exact skeleton topology
        guides.removed_edges = [e for e in STANDARD_GUIDE_EDGES if e not in exact_set]
        guides.custom_edges = [e for e in exact_edges if e not in STANDARD_GUIDE_EDGES]
    else:
        # Fill-missing mode: still suppress standard shortcut edges when BOTH endpoints exist
        # in the skeleton (e.g. chest->shoulder_l replaced by chest->clavicle_l->shoulder_l,
        # spine->chest replaced by spine->spine_upper->chest), while keeping standard edges
        # that connect newly filled missing humanoid pins.
        guides.removed_edges = [
            e for e in STANDARD_GUIDE_EDGES
            if e not in exact_set and e[0] in skeleton_pins and e[1] in skeleton_pins
        ]
        for e in exact_edges:
            if e not in STANDARD_GUIDE_EDGES and e not in guides.custom_edges:
                guides.custom_edges.append(e)

    # Update symmetry center from existing skeleton midline / bilateral pairs
    ax = int(guides.symmetry_axis)
    sym_samples: List[float] = []
    for mid_k in ("pelvis", "chest", "neck"):
        p = guides.get_pin(mid_k)
        if p is not None:
            sym_samples.append(float(p[ax]))
    for pair_base in ("shoulder", "hip"):
        pl = guides.get_pin(f"{pair_base}_l")
        pr = guides.get_pin(f"{pair_base}_r")
        if pl is not None and pr is not None:
            sym_samples.append(0.5 * (float(pl[ax]) + float(pr[ax])))
    if sym_samples:
        guides.symmetry_center = float(np.median(sym_samples))

    return count


def _detect_hand_fingers(
    primary_mesh: Any,
    all_verts: np.ndarray,
    wrist_pos: np.ndarray,
    hand_pos: np.ndarray,
    *,
    height_mm: float,
    facing_sign: float = -1.0,
) -> Dict[str, List[List[float]]]:
    """
    3-tier pose-agnostic hand finger detector (Thumb, Index, Middle, Ring, Pinky; 4 joints each:
    MCP, PIP, DIP, Tip):
      1. Multi-loop cross-section tracking along ``wrist -> hand`` (for splayed/separated fingers).
      2. Hand vertex strip snapping along actual hand mesh width & length (for relaxed/curled hands).
      3. Anatomical 5-finger template fitted inside hand bounds (guaranteed fallback).
    """
    H = max(1.0, float(height_mm))
    w = np.asarray(wrist_pos, dtype=np.float64).reshape(3)
    h = np.asarray(hand_pos, dtype=np.float64).reshape(3)
    hd = h - w
    hd_norm = float(np.linalg.norm(hd))
    if hd_norm < 1e-4:
        return {}
    hand_dir = hd / hd_norm

    # Collect hand-region vertices forward of wrist
    if len(all_verts) > 0:
        rel = all_verts - w[None, :]
        along = rel @ hand_dir
        perp = rel - along[:, None] * hand_dir[None, :]
        perp_d = np.linalg.norm(perp, axis=1)
        mask = (along >= -0.005 * H) & (along <= 0.14 * H) & (perp_d <= 0.08 * H)
        hand_v = all_verts[mask]
    else:
        hand_v = np.zeros((0, 3), dtype=np.float64)

    if len(hand_v) >= 12:
        rel_h = hand_v - w[None, :]
        along_h = rel_h @ hand_dir
        total_hand_len = float(np.percentile(along_h, 99))
        total_hand_len = float(np.clip(total_hand_len, max(hd_norm * 1.4, 0.05 * H), 0.14 * H))
    else:
        total_hand_len = max(hd_norm * 1.85, 0.095 * H)

    # Local width axis (anterior/Thumb -> posterior/Pinky), refined by PCA of hand vertices
    ref_ant = np.array([0.0, facing_sign, 0.0], dtype=np.float64)
    width_axis = ref_ant - float(np.dot(ref_ant, hand_dir)) * hand_dir
    if float(np.linalg.norm(width_axis)) < 1e-4:
        width_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        width_axis = width_axis - float(np.dot(width_axis, hand_dir)) * hand_dir
    width_axis /= max(1e-8, float(np.linalg.norm(width_axis)))

    hand_half_width = 0.022 * H
    if len(hand_v) >= 20:
        rel_h = hand_v - w[None, :]
        along_h = rel_h @ hand_dir
        palm_v = hand_v[(along_h >= 0.15 * total_hand_len) & (along_h <= 0.65 * total_hand_len)]
        if len(palm_v) >= 10:
            p_ctr = np.median(palm_v, axis=0)
            p_rel = palm_v - p_ctr[None, :]
            p_perp = p_rel - (p_rel @ hand_dir)[:, None] * hand_dir[None, :]
            cov = p_perp.T @ p_perp
            _, eigvecs = np.linalg.eigh(cov)
            major = eigvecs[:, -1]
            major = major - float(np.dot(major, hand_dir)) * hand_dir
            if float(np.linalg.norm(major)) > 1e-4:
                major /= float(np.linalg.norm(major))
                if float(np.dot(major, width_axis)) < 0.0:
                    major = -major
                width_axis = major
            w_coords = p_perp @ width_axis
            hand_half_width = float(np.clip(0.5 * (np.percentile(w_coords, 95) - np.percentile(w_coords, 5)), 0.012 * H, 0.042 * H))

    # Tier 1: Multi-loop cross-section tracking along hand_dir
    if primary_mesh is not None:
        try:
            hand_scan = scan_sections(
                primary_mesh,
                axis=hand_dir,
                num_slices=12,
                min_coord=total_hand_len * 0.32,
                max_coord=total_hand_len * 0.95,
                origin=w,
                radius_mm=max(hand_half_width * 2.2, 0.075 * H),
            )
            multi_slices = [s for s in hand_scan.slices if 3 <= int(s["loop_count"]) <= 5]
            if len(multi_slices) >= 2:
                base_s = multi_slices[0]
                tip_s = multi_slices[-1]
                base_loops = sorted(
                    base_s["loops"],
                    key=lambda lp: -float(np.dot(np.asarray(lp["centroid"], dtype=np.float64) - w, width_axis)),
                )
                n_loops = len(base_loops)
                if n_loops == 5:
                    fnames = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
                elif n_loops == 4:
                    fnames = ["Index", "Middle", "Ring", "Pinky"]
                else:
                    fnames = ["Index", "Middle", "Ring"]

                fingers_l: Dict[str, List[List[float]]] = {}
                for idx_f, blp in enumerate(base_loops[: len(fnames)]):
                    fname = fnames[idx_f]
                    p_knuckle = np.asarray(blp["centroid"], dtype=np.float64)
                    best_tip = min(
                        tip_s["loops"],
                        key=lambda lp: float(np.linalg.norm(np.asarray(lp["centroid"]) - p_knuckle)),
                    )
                    p_tip = np.asarray(best_tip["centroid"], dtype=np.float64)
                    if float(np.linalg.norm(p_tip - p_knuckle)) < 0.01 * H:
                        p_tip = p_knuckle + hand_dir * (0.45 * total_hand_len)
                    p_mid = p_knuckle + 0.44 * (p_tip - p_knuckle)
                    p_dist = p_knuckle + 0.76 * (p_tip - p_knuckle)
                    fingers_l[fname] = [
                        [round(float(x), 4) for x in p]
                        for p in (p_knuckle, p_mid, p_dist, p_tip)
                    ]

                if "Thumb" not in fingers_l and "Index" in fingers_l:
                    idx_mcp = np.asarray(fingers_l["Index"][0], dtype=np.float64)
                    th_base = w + 0.28 * total_hand_len * hand_dir + 0.85 * hand_half_width * width_axis
                    th_tip = idx_mcp + 0.15 * total_hand_len * hand_dir + 0.55 * hand_half_width * width_axis
                    th_mid = th_base + 0.45 * (th_tip - th_base)
                    th_dist = th_base + 0.78 * (th_tip - th_base)
                    fingers_l["Thumb"] = [
                        [round(float(x), 4) for x in p]
                        for p in (th_base, th_mid, th_dist, th_tip)
                    ]
                if len(fingers_l) >= 4:
                    return fingers_l
        except Exception:
            pass

    # Tier 2 & 3: Fit anatomical 5-finger layout directly inside actual hand mesh volume
    finger_specs = [
        ("Thumb",  +0.92, 0.24, 0.64),
        ("Index",  +0.62, 0.46, 0.93),
        ("Middle", +0.16, 0.48, 1.00),
        ("Ring",   -0.28, 0.46, 0.94),
        ("Pinky",  -0.72, 0.42, 0.79),
    ]
    palm_center = w + 0.46 * total_hand_len * hand_dir
    if len(hand_v) >= 12:
        rel_h = hand_v - w[None, :]
        along_h = rel_h @ hand_dir
        mid_v = hand_v[(along_h >= 0.30 * total_hand_len) & (along_h <= 0.65 * total_hand_len)]
        if len(mid_v) >= 6:
            palm_center = np.median(mid_v, axis=0)

    fingers_out: Dict[str, List[List[float]]] = {}
    for fname, w_frac, mcp_f, tip_f in finger_specs:
        lat_off = w_frac * hand_half_width * width_axis
        p_mcp = palm_center + (mcp_f - 0.46) * total_hand_len * hand_dir + lat_off
        p_tip = palm_center + (tip_f - 0.46) * total_hand_len * hand_dir + lat_off * (1.12 if fname == "Thumb" else 1.0)

        if len(hand_v) >= 20:
            w_proj = (hand_v - palm_center[None, :]) @ width_axis
            strip_half = max(0.28 * hand_half_width, 0.005 * H)
            target_w = w_frac * hand_half_width
            strip_v = hand_v[np.abs(w_proj - target_w) <= strip_half]
            if len(strip_v) >= 6:
                s_along = (strip_v - w[None, :]) @ hand_dir
                tip_band = strip_v[s_along >= float(np.percentile(s_along, 82))]
                mcp_band = strip_v[
                    (s_along >= (mcp_f - 0.08) * total_hand_len)
                    & (s_along <= (mcp_f + 0.08) * total_hand_len)
                ]
                if len(mcp_band) >= 3:
                    p_mcp = np.median(mcp_band, axis=0)
                if len(tip_band) >= 3:
                    p_tip = np.median(tip_band, axis=0)
                    p_tip = p_mcp + 0.92 * (p_tip - p_mcp)

        # Ensure finger MCP knuckles stay forward of palm center (hand_pos) so chains never fold backwards
        min_mcp_along = hd_norm * (0.65 if fname == "Thumb" else 1.02)
        cur_mcp_along = float(np.dot(p_mcp - w, hand_dir))
        if cur_mcp_along < min_mcp_along:
            p_mcp = p_mcp + (min_mcp_along - cur_mcp_along) * hand_dir

        if float(np.linalg.norm(p_tip - p_mcp)) < 0.012 * H or float(np.dot(p_tip - p_mcp, hand_dir)) <= 0.0:
            p_tip = p_mcp + hand_dir * max(0.015 * H, (tip_f - mcp_f) * total_hand_len)

        p_pip = p_mcp + 0.44 * (p_tip - p_mcp)
        p_dip = p_mcp + 0.76 * (p_tip - p_mcp)
        fingers_out[fname] = [
            [round(float(x), 4) for x in p]
            for p in (p_mcp, p_pip, p_dip, p_tip)
        ]

    return fingers_out


def auto_detect_humanoid_guides(
    mesh_or_group: Any,
    *,
    symmetry_axis: int = 0,
    detect_fingers: bool = True,
    detect_eyes: bool = True,
    prefer_existing_skeleton: bool = True,
    fill_missing_guides: bool = False,
) -> RigGuideSet:
    """
    Analyze a bipedal humanoid mesh (A-pose or T-pose, +Z up) and return a populated
    ``RigGuideSet`` with anatomically centered landmark pins.
    """
    meshes, all_v, all_f = _combine_mesh_geometry(mesh_or_group)
    if len(all_v) == 0:
        raise ValueError("Cannot auto-detect rig guides on an empty mesh.")

    # Choose primary body mesh (largest vertex count) for slicing/island queries
    primary_mesh = max(meshes, key=lambda m: getattr(m, "vertex_count", 0)) if meshes else mesh_or_group

    bmin = all_v.min(axis=0)
    bmax = all_v.max(axis=0)
    ext = bmax - bmin
    H = max(float(ext[2]), 1.0)
    z0 = float(bmin[2])
    z1 = float(bmax[2])
    sym_x = float(0.5 * (bmin[0] + bmax[0]))

    # 1. Global Z cross-section scan
    z_report = scan_sections(primary_mesh, axis="Z", num_slices=36)
    slices = z_report.slices

    def _slices_in_z(lo_frac: float, hi_frac: float) -> List[Dict[str, Any]]:
        lo_z = z0 + lo_frac * H
        hi_z = z0 + hi_frac * H
        return [s for s in slices if lo_z <= float(s["coord_mm"]) <= hi_z and s["loop_count"] > 0]

    # 2. Detect Crotch Z (highest 2->1 leg merge transition in [0.35H, 0.56H])
    z_crotch = z0 + 0.47 * H
    for tr in z_report.transitions:
        mz = float(tr["midpoint_coord_mm"])
        if z0 + 0.34 * H <= mz <= z0 + 0.56 * H:
            if int(tr["from_loops"]) >= 2 and int(tr["to_loops"]) == 1:
                z_crotch = mz

    # 3. Detect Neck Z (smallest total cross-section area in [0.78H, 0.90H])
    neck_band = _slices_in_z(0.78, 0.90)
    if neck_band:
        neck_slice = min(neck_band, key=lambda s: float(s["total_area_mm2"]))
        z_neck = float(neck_slice["coord_mm"])
        # Pick the loop closest to midline sym_x
        neck_loop = min(neck_slice["loops"], key=lambda lp: abs(float(lp["centroid"][0]) - sym_x))
        y_neck = float(neck_loop["centroid"][1])
    else:
        z_neck = z0 + 0.835 * H
        y_neck = float(0.5 * (bmin[1] + bmax[1]))

    # 4. Detect Torso width at waist (between crotch and chest) for arm isolation
    z_waist = z_crotch + 0.35 * (z_neck - z_crotch)
    waist_band = [s for s in slices if abs(float(s["coord_mm"]) - z_waist) <= 0.05 * H and s["loop_count"] > 0]
    torso_hw = 0.095 * H
    y_waist = y_neck
    if waist_band:
        ws = min(waist_band, key=lambda s: abs(float(s["coord_mm"]) - z_waist))
        # Midline torso loop (largest area containing sym_x)
        mid_loops = [lp for lp in ws["loops"] if float(lp["bounds_min_mm"][0]) <= sym_x <= float(lp["bounds_max_mm"][0])]
        torso_lp = max(mid_loops, key=lambda lp: float(lp["area_mm2"])) if mid_loops else max(ws["loops"], key=lambda lp: float(lp["area_mm2"]))
        torso_hw = max(0.05 * H, 0.5 * (float(torso_lp["bounds_max_mm"][0]) - float(torso_lp["bounds_min_mm"][0])))
        y_waist = float(torso_lp["centroid"][1])

    # Determine facing direction (-Y vs +Y) from foot extension below ankle
    foot_verts = all_v[all_v[:, 2] <= z0 + 0.08 * H]
    if len(foot_verts) > 0:
        y_foot_min = float(foot_verts[:, 1].min())
        y_foot_max = float(foot_verts[:, 1].max())
        facing_sign = -1.0 if abs(y_foot_min - y_waist) >= abs(y_foot_max - y_waist) else 1.0
    else:
        facing_sign = -1.0

    # 5. Legs: Hip_L, Knee_L, Ankle_L, Toe_L
    def _left_leg_centroid(target_z: float, fallback_x: float) -> np.ndarray:
        band = [s for s in slices if abs(float(s["coord_mm"]) - target_z) <= 0.05 * H and s["loop_count"] > 0]
        if band:
            sl = min(band, key=lambda s: abs(float(s["coord_mm"]) - target_z))
            left_lps = [lp for lp in sl["loops"] if float(lp["centroid"][0]) > sym_x + 0.01 * H]
            if left_lps:
                best = max(left_lps, key=lambda lp: float(lp["area_mm2"]))
                return np.asarray(best["centroid"], dtype=np.float64)
        return np.array([sym_x + fallback_x, y_waist, target_z], dtype=np.float64)

    upper_thigh = _left_leg_centroid(z_crotch - 0.02 * H, 0.06 * H)
    z_hip = z_crotch + 0.032 * H
    hip_x = sym_x + (upper_thigh[0] - sym_x) * 0.92  # slightly medial into acetabulum
    hip_l = np.array([hip_x, upper_thigh[1], z_hip], dtype=np.float64)
    pelvis = np.array([sym_x, upper_thigh[1] + 0.002 * H, z_hip - 0.003 * H], dtype=np.float64)

    knee_z = z0 + 0.52 * (z_crotch - z0)
    knee_l = _left_leg_centroid(knee_z, 0.065 * H)

    # Ankle pinch in [0.03H, 0.09H]
    ankle_band = _slices_in_z(0.03, 0.09)
    if ankle_band:
        ankle_sl = min(ankle_band, key=lambda s: float(s["total_area_mm2"]))
        ankle_z = float(ankle_sl["coord_mm"])
    else:
        ankle_z = z0 + 0.048 * H
    ankle_l = _left_leg_centroid(ankle_z, 0.07 * H)

    # Toe_L: anterior extremity of left foot
    l_foot_v = all_v[(all_v[:, 2] <= z0 + 0.06 * H) & (all_v[:, 0] > sym_x + 0.01 * H)]
    if len(l_foot_v) > 0:
        toe_y = float(l_foot_v[:, 1].min()) if facing_sign < 0 else float(l_foot_v[:, 1].max())
        toe_y_in = toe_y - facing_sign * (0.01 * H)
        toe_l = np.array([ankle_l[0], toe_y_in, z0 + 0.012 * H], dtype=np.float64)
    else:
        toe_l = np.array([ankle_l[0], ankle_l[1] + facing_sign * 0.08 * H, z0 + 0.012 * H], dtype=np.float64)

    # 6. Spine, Chest, Neck, Chin, Head_Top
    z_chest = z_neck - 0.055 * H
    z_spine = pelvis[2] + 0.52 * (z_chest - pelvis[2])
    chest_v = all_v[(np.abs(all_v[:, 2] - z_chest) <= 0.025 * H) & (np.abs(all_v[:, 0] - sym_x) <= torso_hw)]
    y_chest = float(np.median(chest_v[:, 1])) if len(chest_v) > 0 else y_neck
    spine_v = all_v[(np.abs(all_v[:, 2] - z_spine) <= 0.025 * H) & (np.abs(all_v[:, 0] - sym_x) <= torso_hw)]
    y_spine = float(np.median(spine_v[:, 1])) if len(spine_v) > 0 else y_waist

    spine = np.array([sym_x, y_spine, z_spine], dtype=np.float64)
    chest = np.array([sym_x, y_chest, z_chest], dtype=np.float64)
    neck = np.array([sym_x, y_neck, z_neck], dtype=np.float64)

    head_v = all_v[all_v[:, 2] >= z_neck + 0.01 * H]
    y_head_ctr = float(np.median(head_v[:, 1])) if len(head_v) > 0 else y_neck
    if len(head_v) > 0:
        y_face_front = float(np.percentile(head_v[:, 1], 5 if facing_sign < 0 else 95))
    else:
        y_face_front = y_neck + facing_sign * 0.05 * H
    # Head base / jaw-level pivot between Neck and Head (centered inside skull)
    chin = np.array([sym_x, y_head_ctr, z_neck + 0.045 * H], dtype=np.float64)
    head_top = np.array([sym_x, y_head_ctr, z1 - 0.006 * H], dtype=np.float64)

    # Jaw hinge (inside skull below ear), Jaw tip (front chin/lower lip), and Mouth corners (L/R)
    head_h = max(0.06 * H, float(head_top[2] - chin[2]))
    jaw = np.array([sym_x, y_head_ctr + facing_sign * 0.012 * H, chin[2] + 0.24 * head_h], dtype=np.float64)
    jaw_tip = np.array([sym_x, y_face_front - facing_sign * 0.012 * H, chin[2] + 0.06 * head_h], dtype=np.float64)
    mouth_y = y_face_front - facing_sign * 0.014 * H
    mouth_z = chin[2] + 0.20 * head_h
    mouth_l = np.array([sym_x + 0.014 * H, mouth_y, mouth_z], dtype=np.float64)

    # 7. Arms (Pose-agnostic: works for T-pose and A-pose!)
    arm_mask = (all_v[:, 0] > sym_x + torso_hw * 0.90) & (all_v[:, 2] > z_crotch - 0.10 * H)
    arm_verts = all_v[arm_mask]

    # Shoulder deltoid cap height at X near torso_hw
    sh_x = sym_x + torso_hw * 1.05
    sh_band = all_v[
        (all_v[:, 0] >= sym_x + torso_hw * 0.85)
        & (all_v[:, 0] <= sym_x + torso_hw * 1.35)
        & (all_v[:, 2] >= z_chest - 0.08 * H)
        & (all_v[:, 2] <= z_neck + 0.03 * H)
    ]
    if len(sh_band) > 10:
        sh_z_top = float(np.percentile(sh_band[:, 2], 95))
        sh_z_bot = float(np.percentile(sh_band[:, 2], 15))
        sh_z = sh_z_bot + 0.62 * (sh_z_top - sh_z_bot)
        sh_y = float(np.median(sh_band[:, 1]))
    else:
        sh_z = z_neck - 0.038 * H
        sh_y = y_chest
    shoulder_l = np.array([sh_x, sh_y, sh_z], dtype=np.float64)

    if len(arm_verts) > 10:
        dists_from_sh = np.linalg.norm(arm_verts - shoulder_l[None, :], axis=1)
        far_idx = int(np.argmax(dists_from_sh))
        hand_tip = arm_verts[far_idx].copy()
        arm_span = float(dists_from_sh[far_idx])
        arm_dir = (hand_tip - shoulder_l) / max(1e-6, arm_span)

        # Sweep oblique slices along shoulder -> hand_tip to find true interior elbow & wrist centers
        arm_scan = scan_sections(
            primary_mesh,
            axis=arm_dir,
            num_slices=12,
            min_coord=arm_span * 0.12,
            max_coord=arm_span * 0.96,
            origin=shoulder_l,
            radius_mm=0.14 * H,
        )
        valid_arm_s = [s for s in arm_scan.slices if s["loop_count"] > 0]

        def _arm_loop_near(frac: float) -> Optional[np.ndarray]:
            target_t = frac * arm_span
            if not valid_arm_s:
                return None
            sl = min(valid_arm_s, key=lambda s: abs(float(s["coord_mm"]) - target_t))
            lp = max(sl["loops"], key=lambda x: float(x["area_mm2"]))
            return np.asarray(lp["centroid"], dtype=np.float64)

        elbow_l = _arm_loop_near(0.42)
        if elbow_l is None:
            elbow_l = shoulder_l + arm_dir * (0.42 * arm_span)

        # Wrist pinch in [0.72, 0.86] of shoulder -> fingertip span
        wrist_band = [
            s for s in valid_arm_s
            if 0.70 * arm_span <= float(s["coord_mm"]) <= 0.86 * arm_span
        ]
        if wrist_band:
            w_sl = min(wrist_band, key=lambda s: float(s["total_area_mm2"]))
            w_lp = max(w_sl["loops"], key=lambda x: float(x["area_mm2"]))
            wrist_l = np.asarray(w_lp["centroid"], dtype=np.float64)
        else:
            wrist_l = _arm_loop_near(0.78)
            if wrist_l is None:
                wrist_l = shoulder_l + arm_dir * (0.78 * arm_span)

        # Palm center ~35% from wrist toward hand_tip
        hand_vec = hand_tip - wrist_l
        hand_len = max(1e-3, float(np.linalg.norm(hand_vec)))
        hand_dir = hand_vec / hand_len
        hand_l = wrist_l + hand_dir * (0.35 * hand_len)
    else:
        elbow_l = shoulder_l + np.array([0.12 * H, 0.0, -0.10 * H])
        wrist_l = elbow_l + np.array([0.10 * H, facing_sign * 0.04 * H, -0.10 * H])
        hand_l = wrist_l + np.array([0.02 * H, facing_sign * 0.01 * H, -0.02 * H])
        hand_tip = hand_l + np.array([0.04 * H, facing_sign * 0.02 * H, -0.04 * H])
        hand_dir = (hand_tip - wrist_l) / max(1e-6, float(np.linalg.norm(hand_tip - wrist_l)))
        hand_len = float(np.linalg.norm(hand_tip - wrist_l))

    guides = RigGuideSet(
        symmetry_axis=int(symmetry_axis),
        symmetry_center=sym_x,
        metadata={
            "height_mm": round(H, 3),
            "facing_sign_y": facing_sign,
            "crotch_z_mm": round(z_crotch, 3),
            "neck_z_mm": round(z_neck, 3),
        },
    )

    # Set midline pins
    for pname, pval in [
        ("pelvis", pelvis),
        ("spine", spine),
        ("chest", chest),
        ("neck", neck),
        ("chin", chin),
        ("head_top", head_top),
        ("jaw", jaw),
        ("jaw_tip", jaw_tip),
    ]:
        guides.set_pin(pname, pval, mirror=False)

    # Set bilateral pins (auto-mirrors L -> R)
    for pname, pval in [
        ("mouth_l", mouth_l),
        ("shoulder_l", shoulder_l),
        ("elbow_l", elbow_l),
        ("wrist_l", wrist_l),
        ("hand_l", hand_l),
        ("hip_l", hip_l),
        ("knee_l", knee_l),
        ("ankle_l", ankle_l),
        ("toe_l", toe_l),
    ]:
        guides.set_pin(pname, pval, mirror=True)

    # 8. Optional Eyeball Island Detection
    if detect_eyes and isinstance(primary_mesh, MeshObject):
        try:
            islands = primary_mesh.get_islands_info()
            eye_cands = []
            for isl in islands:
                ctr = np.asarray(isl["centroid_mm"], dtype=np.float64)
                i_ext = np.asarray(isl["extents_mm"], dtype=np.float64)
                max_e = float(np.max(i_ext))
                min_e = float(np.min(i_ext))
                if (
                    ctr[2] > z_neck + 0.03 * H
                    and ctr[0] > sym_x + 0.005 * H
                    and 0.008 * H <= max_e <= 0.04 * H
                    and min_e / max(1e-6, max_e) > 0.55
                ):
                    eye_cands.append(ctr)
            if eye_cands:
                # Pick anterior-most eyeball candidate
                best_eye = min(eye_cands, key=lambda c: c[1]) if facing_sign < 0 else max(eye_cands, key=lambda c: c[1])
                guides.set_pin("eye_l", best_eye, mirror=True)
        except Exception:
            pass

    # 9. If the model already has an existing skeleton, seed Guide Pins directly from its bones FIRST
    extracted_from_skeleton = False
    if prefer_existing_skeleton:
        existing_bones = _collect_existing_bones(mesh_or_group)
        if len(existing_bones) >= 1:
            extracted = _extract_guides_from_skeleton(
                existing_bones,
                guides,
                detect_fingers=detect_fingers,
                exact_mode=not fill_missing_guides,
            )
            if extracted > 0:
                extracted_from_skeleton = True
                guides.metadata["source"] = "existing_skeleton"
                guides.metadata["extracted_bone_pins"] = int(extracted)
                guides.metadata["fill_missing_guides"] = bool(fill_missing_guides)

    # 10. Automatic Hand Finger Extraction from mesh (only when no existing skeleton, or when fill_missing_guides=True)
    should_detect_mesh_fingers = detect_fingers and not guides.fingers_l and (
        not extracted_from_skeleton or fill_missing_guides
    )
    if should_detect_mesh_fingers:
        eff_wrist_l = guides.get_pin("wrist_l")
        eff_hand_l = guides.get_pin("hand_l")
        if eff_wrist_l is not None and eff_hand_l is not None:
            eff_len = float(np.linalg.norm(eff_hand_l - eff_wrist_l))
            if eff_len > 0.005 * H:
                try:
                    fingers_l = _detect_hand_fingers(
                        primary_mesh,
                        all_v,
                        eff_wrist_l,
                        eff_hand_l,
                        height_mm=H,
                        facing_sign=facing_sign,
                    )
                    if fingers_l:
                        guides.fingers_l = fingers_l
                        guides.mirror_left_to_right()
                except Exception:
                    pass
    elif not detect_fingers and extracted_from_skeleton:
        guides.fingers_l = {}
        guides.fingers_r = {}

    return guides


@dataclass
class AutoRigResult:
    """Result returned by ``build_rig_from_guides`` / ``auto_rig_humanoid``."""

    root_bone: Bone
    bones: Dict[str, Bone]
    guides: RigGuideSet
    bindings: List[SkinBinding] = field(default_factory=list)
    verification: Optional[RigVerificationReport] = None
    weight_method: str = "voxel"
    skin_method: str = "dual_quaternion"
    elapsed_seconds: float = 0.0

    @property
    def bone_count(self) -> int:
        return len(self.bones)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bone_count": len(self.bones),
            "bone_names": list(self.bones.keys()),
            "weight_method": self.weight_method,
            "skin_method": self.skin_method,
            "elapsed_seconds": round(float(self.elapsed_seconds), 4),
            "guides": self.guides.to_dict(),
            "verification": self.verification.to_dict() if self.verification is not None else None,
        }


def build_rig_from_guides(
    mesh_or_group: Any,
    guides: RigGuideSet,
    *,
    skin_method: str = "dual_quaternion",
    weight_method: str = "voxel",
    include_fingers: bool = True,
    orient_hinges: bool = True,
    verify: bool = True,
    smooth_iters: int = 1,
    voxel_res: int = 56,
) -> AutoRigResult:
    """
    Construct a full hierarchical humanoid ``Bone`` rig from ``guides``, automatically
    orient all limb & digit hinges, mirror L->R frames, bind skin weights (``"voxel"``,
    ``"heat"``, ``"geodesic"``, or ``"distance"``), and run ``verify_rig``.
    """
    import time
    t0 = time.perf_counter()
    meshes, all_v, _ = _combine_mesh_geometry(mesh_or_group)
    H = float(guides.metadata.get("height_mm", 170.0))
    if H <= 1.0 and len(all_v) > 0:
        H = max(1.0, float(all_v[:, 2].max() - all_v[:, 2].min()))
    facing_sign = float(guides.metadata.get("facing_sign_y", -1.0))

    def _p(name: str, fallback: Sequence[float]) -> np.ndarray:
        pt = guides.get_pin(name)
        return pt if pt is not None else np.asarray(fallback, dtype=np.float64)

    pelvis_p = _p("pelvis", [0.0, 0.0, 0.50 * H])
    spine_p = _p("spine", [0.0, 0.0, 0.64 * H])
    chest_p = _p("chest", [0.0, 0.0, 0.78 * H])
    neck_p = _p("neck", [0.0, 0.0, 0.84 * H])
    head_base_p = _p("chin", neck_p + np.array([0.0, 0.0, 0.045 * H]))
    head_top_p = _p("head_top", [0.0, 0.0, H])

    r_torso = max(1.0, 0.018 * H)
    r_limb = max(0.8, 0.012 * H)
    r_hand = max(0.4, 0.006 * H)

    bones: Dict[str, Bone] = {}

    # Midline spine & head (curl forward toward facing_sign * Y)
    fwd = np.array([0.0, facing_sign, 0.0], dtype=np.float64)
    bones["Pelvis"] = Bone.from_points("Pelvis", pelvis_p, spine_p, radius=r_torso, bend_direction=fwd)
    bones["Spine"] = bones["Pelvis"].add_child_bone_world("Spine", spine_p, chest_p, radius=r_torso * 0.9, bend_direction=fwd)
    bones["Chest"] = bones["Spine"].add_child_bone_world("Chest", chest_p, neck_p, radius=r_torso * 0.85, bend_direction=fwd)
    bones["Neck"] = bones["Chest"].add_child_bone_world("Neck", neck_p, head_base_p, radius=r_limb, bend_direction=fwd)
    bones["Head"] = bones["Neck"].add_child_bone_world("Head", head_base_p, head_top_p, radius=r_limb * 1.2, bend_direction=fwd)

    # Optional Jaw & Mouth corner bones (parented under Head)
    jaw_p = guides.get_pin("jaw")
    jaw_tip_p = guides.get_pin("jaw_tip")
    if jaw_p is not None and jaw_tip_p is not None and float(np.linalg.norm(jaw_tip_p - jaw_p)) > 1e-3:
        bones["Jaw"] = bones["Head"].add_child_bone_world(
            "Jaw", jaw_p, jaw_tip_p, radius=max(0.35, 0.006 * H), bend_axis=[1.0, 0.0, 0.0]
        )

    for side in ("L", "R"):
        mp = guides.get_pin(f"mouth_{side.lower()}")
        if mp is not None:
            m_tail = mp + fwd * (0.010 * H)
            bones[f"Mouth_{side}"] = bones["Head"].add_child_bone_world(
                f"Mouth_{side}", mp, m_tail, radius=max(0.25, 0.0035 * H), bend_direction=[0.0, 0.0, -1.0]
            )

    # Optional eyes
    for side in ("L", "R"):
        ep = guides.get_pin(f"eye_{side.lower()}")
        if ep is not None:
            bones[f"Eye_{side}"] = bones["Head"].add_child_bone_world(
                f"Eye_{side}", ep, ep + fwd * (0.018 * H), radius=max(0.3, 0.0045 * H), bend_direction=[0.0, 0.0, -1.0]
            )

    # Arms & Legs (L and R)
    for side in ("L", "R"):
        s = side.lower()
        sign = 1.0 if side == "L" else -1.0
        sh = _p(f"shoulder_{s}", [sign * 0.11 * H, 0.0, 0.80 * H])
        el = _p(f"elbow_{s}", [sign * 0.19 * H, 0.0, 0.67 * H])
        wr = _p(f"wrist_{s}", [sign * 0.27 * H, facing_sign * 0.04 * H, 0.56 * H])
        ha = _p(f"hand_{s}", wr + np.array([sign * 0.02 * H, facing_sign * 0.01 * H, -0.02 * H]))

        clav_head = _p(f"clavicle_{s}", chest_p)
        bones[f"Clavicle_{side}"] = bones["Chest"].add_child_bone_world(f"Clavicle_{side}", clav_head, sh, radius=r_limb * 0.9, bend_direction=fwd)
        bones[f"UpperArm_{side}"] = bones[f"Clavicle_{side}"].add_child_bone_world(f"UpperArm_{side}", sh, el, radius=r_limb, bend_direction=fwd)
        bones[f"Forearm_{side}"] = bones[f"UpperArm_{side}"].add_child_bone_world(f"Forearm_{side}", el, wr, radius=r_limb * 0.8, bend_direction=fwd)
        palm_inward = np.array([-sign, 0.0, 0.0], dtype=np.float64)
        bones[f"Hand_{side}"] = bones[f"Forearm_{side}"].add_child_bone_world(f"Hand_{side}", wr, ha, radius=r_hand, bend_direction=palm_inward)

        # Fingers: auto-refit to current wrist/hand pins if missing or if user moved wrist/hand pins
        if include_fingers:
            if side == "L":
                need_refit = not bool(guides.fingers_l)
                if not need_refit and "Middle" in guides.fingers_l:
                    mid_mcp = np.asarray(guides.fingers_l["Middle"][0], dtype=np.float64)
                    if float(np.linalg.norm(mid_mcp - ha)) > 0.06 * H:
                        need_refit = True
                if need_refit:
                    primary_m = max(meshes, key=lambda m: getattr(m, "vertex_count", 0)) if meshes else None
                    detected = _detect_hand_fingers(
                        primary_m,
                        all_v,
                        wr,
                        ha,
                        height_mm=H,
                        facing_sign=facing_sign,
                    )
                    if detected:
                        guides.fingers_l = detected
                        guides.mirror_left_to_right()
            fdict = guides.fingers_l if side == "L" else guides.fingers_r
            for fname, jpts in fdict.items():
                if len(jpts) < 4:
                    continue
                prev_b = bones[f"Hand_{side}"]
                for k in range(3):
                    bname = f"{fname}{k + 1}_{side}"
                    prev_b = prev_b.add_child_bone_world(
                        bname, jpts[k], jpts[k + 1], radius=max(0.15, r_hand * (0.45 - 0.08 * k)), bend_direction=palm_inward
                    )
                    bones[bname] = prev_b

        # Legs
        hip = _p(f"hip_{s}", [sign * 0.055 * H, 0.0, 0.50 * H])
        knee = _p(f"knee_{s}", [sign * 0.065 * H, 0.0, 0.27 * H])
        ankle = _p(f"ankle_{s}", [sign * 0.075 * H, 0.0, 0.048 * H])
        toe = _p(f"toe_{s}", [sign * 0.075 * H, facing_sign * 0.08 * H, 0.012 * H])

        bones[f"Thigh_{side}"] = bones["Pelvis"].add_child_bone_world(f"Thigh_{side}", hip, knee, radius=r_limb * 1.25, bend_axis=[1.0, 0.0, 0.0])
        bones[f"Shin_{side}"] = bones[f"Thigh_{side}"].add_child_bone_world(f"Shin_{side}", knee, ankle, radius=r_limb, bend_axis=[1.0, 0.0, 0.0])
        bones[f"Foot_{side}"] = bones[f"Shin_{side}"].add_child_bone_world(f"Foot_{side}", ankle, toe, radius=r_limb * 0.8, bend_axis=[1.0, 0.0, 0.0])

    # Orient limb & hand digit hinges cleanly, then mirror L -> R frames for exact symmetry
    if orient_hinges:
        Bone.orient_chain_hinges([bones["UpperArm_L"], bones["Forearm_L"]], bend_direction=fwd)
        Bone.orient_chain_hinges([bones["Thigh_L"], bones["Shin_L"], bones["Foot_L"]], bend_axis=[1.0, 0.0, 0.0])
        if bones["Hand_L"].child_bones:
            Bone.orient_hand_digits(bones["Hand_L"])
        bones["Clavicle_L"].mirror_to_opposite(axis=int(guides.symmetry_axis), center=float(guides.symmetry_center), recursive=True)
        bones["Thigh_L"].mirror_to_opposite(axis=int(guides.symmetry_axis), center=float(guides.symmetry_center), recursive=True)

    # Build bones for any user-added custom guide pins (e.g. tails, ears, wings, extra segments)
    if getattr(guides, "custom_edges", None):
        pin_to_bone: Dict[str, Bone] = {
            "pelvis": bones["Pelvis"],
            "spine": bones["Spine"],
            "chest": bones["Chest"],
            "neck": bones["Neck"],
            "chin": bones["Head"],
            "head_top": bones["Head"],
        }
        if "Jaw" in bones:
            pin_to_bone["jaw"] = bones["Jaw"]
            pin_to_bone["jaw_tip"] = bones["Jaw"]
        for side in ("L", "R"):
            s = side.lower()
            pin_to_bone[f"shoulder_{s}"] = bones[f"UpperArm_{side}"]
            pin_to_bone[f"elbow_{s}"] = bones[f"Forearm_{side}"]
            pin_to_bone[f"wrist_{s}"] = bones[f"Hand_{side}"]
            pin_to_bone[f"hand_{s}"] = bones[f"Hand_{side}"]
            pin_to_bone[f"hip_{s}"] = bones[f"Thigh_{side}"]
            pin_to_bone[f"knee_{s}"] = bones[f"Shin_{side}"]
            pin_to_bone[f"ankle_{s}"] = bones[f"Foot_{side}"]
            pin_to_bone[f"toe_{s}"] = bones[f"Foot_{side}"]
            if f"Mouth_{side}" in bones:
                pin_to_bone[f"mouth_{s}"] = bones[f"Mouth_{side}"]
            if f"Eye_{side}" in bones:
                pin_to_bone[f"eye_{s}"] = bones[f"Eye_{side}"]

        # Iteratively attach custom pins whose parent (or child, for root-parent pins) is already mapped
        pending = [(str(a).lower(), str(b).lower()) for a, b in guides.custom_edges]
        standard_pins_set = set(pin_to_bone.keys())
        for _ in range(max(1, len(pending) + 2)):
            if not pending:
                break
            next_pending = []
            progressed = False
            for a, b in pending:
                pa = guides.get_pin(a)
                pb = guides.get_pin(b)
                if pa is None or pb is None:
                    continue
                if a in pin_to_bone and b not in pin_to_bone:
                    if float(np.linalg.norm(pb - pa)) > 1e-3:
                        bname = "_".join(
                            part.upper() if part in ("l", "r") else part.capitalize()
                            for part in b.split("_")
                        )
                        if bname in bones:
                            bname = f"Custom_{bname}"
                        new_b = pin_to_bone[a].add_child_bone_world(
                            bname, pa, pb, radius=max(0.3, r_limb * 0.7), bend_direction=fwd
                        )
                        bones[bname] = new_b
                        pin_to_bone[b] = new_b
                    else:
                        pin_to_bone[b] = pin_to_bone[a]
                    progressed = True
                elif b in pin_to_bone and a not in pin_to_bone and a not in standard_pins_set:
                    # Parent pin added above an existing root pin (e.g. parent of pelvis)
                    if float(np.linalg.norm(pb - pa)) > 1e-3:
                        bname = "_".join(
                            part.upper() if part in ("l", "r") else part.capitalize()
                            for part in a.split("_")
                        )
                        if bname in bones:
                            bname = f"Custom_{bname}"
                        new_b = pin_to_bone[b].add_child_bone_world(
                            bname, pb, pa, radius=max(0.3, r_limb * 0.7), bend_direction=fwd
                        )
                        bones[bname] = new_b
                        pin_to_bone[a] = new_b
                    else:
                        pin_to_bone[a] = pin_to_bone[b]
                    progressed = True
                elif a in pin_to_bone and b in pin_to_bone:
                    continue
                else:
                    next_pending.append((a, b))
            pending = next_pending
            if not progressed:
                break

    root = bones["Pelvis"]
    root.capture_rest_pose(recursive=True)
    bone_list = root.skeleton_bones

    # Skin all target meshes
    bindings: List[SkinBinding] = []
    for m in meshes:
        if getattr(m, "vertex_count", 0) == 0:
            continue
        W = compute_bone_weights(
            m,
            bone_list,
            method=weight_method,
            power=4.0,
            max_influences=4,
            isolate_sides=True,
            symmetry_axis=int(guides.symmetry_axis),
            symmetry_center=float(guides.symmetry_center),
            smooth_iters=int(smooth_iters),
            voxel_res=int(voxel_res),
        )
        b = root.skin(m, bones=bone_list, weights=W, skin_method=skin_method)
        bindings.append(b)

    report = None
    if verify:
        report = verify_rig(
            mesh_or_group,
            bones=bone_list,
            symmetry_axis=int(guides.symmetry_axis),
            symmetry_center=float(guides.symmetry_center),
        )

    return AutoRigResult(
        root_bone=root,
        bones=bones,
        guides=guides,
        bindings=bindings,
        verification=report,
        weight_method=str(weight_method),
        skin_method=str(skin_method),
        elapsed_seconds=float(time.perf_counter() - t0),
    )


def auto_rig_humanoid(
    mesh_or_group: Any,
    *,
    skin_method: str = "dual_quaternion",
    weight_method: str = "voxel",
    include_fingers: bool = True,
    detect_eyes: bool = True,
    orient_hinges: bool = True,
    verify: bool = True,
) -> AutoRigResult:
    """One-call convenience wrapper: auto-detects humanoid guide pins and builds a skinned rig."""
    guides = RigGuideSet.auto_detect(
        mesh_or_group,
        detect_fingers=include_fingers,
        detect_eyes=detect_eyes,
    )
    return build_rig_from_guides(
        mesh_or_group,
        guides,
        skin_method=skin_method,
        weight_method=weight_method,
        include_fingers=include_fingers,
        orient_hinges=orient_hinges,
        verify=verify,
    )


__all__ = [
    "STANDARD_GUIDE_PINS",
    "STANDARD_GUIDE_EDGES",
    "RigGuideSet",
    "AutoRigResult",
    "auto_detect_humanoid_guides",
    "build_rig_from_guides",
    "auto_rig_humanoid",
]
