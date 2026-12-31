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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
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
from .landmarks import (
    LANDMARK_DETECTORS,
    BaseLandmarkDetector,
    LandmarkContext,
    detect_landmarks_for_template,
    register_landmark_detector,
)
from .templates import (
    RIG_TEMPLATES,
    RigTemplate,
    RigTemplateNode,
    resolve_template,
)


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
    custom_edges: List[Tuple[str, str]] = field(default_factory=list)
    removed_edges: List[Tuple[str, str]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def _parse_finger_pin_key(name: str) -> Optional[Tuple[str, int, str]]:
        """Parse ``finger_<name>_<idx>_<l|r>`` (e.g. ``finger_index_0_l``) -> ``('Index', 0, 'l')``."""
        raw = str(name).strip().lower()
        if not raw.startswith("finger_"):
            return None
        parts = raw.split("_")
        if len(parts) != 4:
            return None
        side = parts[3]
        if side not in ("l", "r"):
            return None
        try:
            idx = int(parts[2])
        except ValueError:
            return None
        fname = parts[1].capitalize()
        return fname, idx, side

    def iter_all_pins(self) -> List[Tuple[str, np.ndarray]]:
        """Return ``(pin_name, xyz)`` for all pins in this guide set."""
        return [
            (k, np.asarray(v, dtype=np.float64).reshape(3))
            for k, v in self.pins.items()
        ]

    def get_pin(self, name: str) -> Optional[np.ndarray]:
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
        """Set a guide pin position (optionally snapping inside ``snap_mesh`` and mirroring L<->R)."""
        pt = np.asarray(point, dtype=np.float64).reshape(3)
        if snap_mesh is not None:
            pt = _snap_to_slice_center(snap_mesh, pt, snap_axis)
        rounded = [round(float(x), 4) for x in pt]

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
        """Mirror all ``*_l`` pins onto ``*_r`` across ``symmetry_axis``."""
        ax = int(self.symmetry_axis)
        c = float(self.symmetry_center)
        for k, v in list(self.pins.items()):
            if k.endswith("_l"):
                mir = list(v)
                mir[ax] = round(2.0 * c - float(mir[ax]), 4)
                self.pins[k[:-2] + "_r"] = mir

    def get_all_edges(self) -> List[Tuple[str, str]]:
        """Return all active ``(parent_pin, child_pin)`` preview/skeleton edges."""
        removed = {(str(a).lower(), str(b).lower()) for a, b in self.removed_edges}
        edges: List[Tuple[str, str]] = []
        seen = set()

        for a, b in STANDARD_GUIDE_EDGES:
            if (a, b) not in removed and a in self.pins and b in self.pins:
                edges.append((a, b))
                seen.add((a, b))

        for a, b in self.custom_edges:
            a_norm = str(a).strip().lower()
            b_norm = str(b).strip().lower()
            if (a_norm, b_norm) not in seen and a_norm in self.pins and b_norm in self.pins:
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
                # BFS all descendants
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
                    if dn in self.pins:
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
                    if (p0, ch) not in self.custom_edges and p0 in self.pins and ch in self.pins:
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

    def resolve_pin_or_bone(self, name: str) -> Optional[str]:
        """Resolve a guide pin name OR an existing skeleton bone name (via ``metadata['bone_to_pin']``)."""
        raw = str(name or "").strip()
        if not raw:
            return None
        low = raw.lower()
        if low in self.pins:
            return low
        bmap = self.metadata.get("bone_to_pin")
        if isinstance(bmap, dict):
            if raw in bmap and str(bmap[raw]).lower() in self.pins:
                return str(bmap[raw]).lower()
            for bk, pk in bmap.items():
                if str(bk).strip().lower() == low and str(pk).lower() in self.pins:
                    return str(pk).lower()
        return None

    def attach_template(
        self,
        parent_pin: str,
        template: Union["RigTemplate", str, Dict[str, Any]],
        *,
        prefix: str = "",
        suffix: str = "",
        mirror: bool = False,
        height_mm: Optional[float] = None,
    ) -> List[str]:
        """
        Attach a body-part (or sub-) ``RigTemplate`` onto an existing guide pin (or bone name).

        - ``parent_pin`` may be either a guide pin key (e.g. ``'chest'``) or an existing bone name
          recorded in ``metadata['bone_to_pin']`` (e.g. ``'Spine_Upper'``, ``'Chest'``).
        - ``template`` may be a template name (e.g. ``'wing_l'``, ``'tail_scorpion'``, ``'arm_l'``),
          a ``RigTemplate`` instance, or a serialized ``RigTemplate`` dict.
        - When ``mirror=True``, also attaches the mirrored template onto the opposite L/R parent
          pin (or onto the same midline parent pin if ``parent_pin`` is midline, e.g. attaching
          both left & right wings to ``'chest'`` in one call).
        """
        pkey = self.resolve_pin_or_bone(parent_pin)
        if pkey is None:
            raise KeyError(f"Parent guide pin or bone '{parent_pin}' not found.")

        tpl = resolve_template(template)
        if prefix or suffix:
            tpl = tpl.with_prefix(prefix=prefix, suffix=suffix)

        ref_h = float(height_mm) if height_mm is not None else float(self.metadata.get("height_mm", 160.0))
        if ref_h <= 1e-3:
            ref_h = 160.0

        def _attach_one(anchor_key: str, sub_tpl: "RigTemplate") -> List[str]:
            created_here: List[str] = []
            name_map: Dict[str, str] = {}

            def _dedup(cand: str) -> str:
                if cand not in self.pins and cand not in name_map.values():
                    return cand
                sd = "_l" if cand.endswith("_l") else ("_r" if cand.endswith("_r") else "")
                base = cand[:-2] if sd else cand
                idx = 2
                while True:
                    c2 = f"{base}_{idx}{sd}"
                    if c2 not in self.pins and c2 not in name_map.values():
                        return c2
                    idx += 1

            for nkey in sub_tpl.topological_order():
                nd = sub_tpl.nodes[nkey]
                if nd.metadata.get("optional_in_fill"):
                    continue
                placed_parents = [name_map[p] for p in sub_tpl.parents_of(nkey) if p in name_map]
                eff_parent = placed_parents[0] if placed_parents else anchor_key
                p_pos = self.get_pin(eff_parent)
                if p_pos is None:
                    p_pos = np.zeros(3, dtype=np.float64)

                if nd.rel_offset is not None:
                    pos = p_pos + np.asarray(nd.rel_offset, dtype=np.float64) * ref_h
                else:
                    pos = p_pos + np.array([0.0, 0.0, 0.08 * ref_h], dtype=np.float64)

                new_pin = _dedup(nd.name)
                name_map[nkey] = new_pin
                self.pins[new_pin] = [round(float(x), 4) for x in pos]
                created_here.append(new_pin)

                # Propagate template node's bone-building spec onto this guide set
                b_spec = nd.to_build_spec()
                if b_spec:
                    self.metadata.setdefault("node_specs", {})[new_pin] = b_spec

                if (eff_parent, new_pin) not in self.custom_edges:
                    self.custom_edges.append((eff_parent, new_pin))
                for extra_p in placed_parents[1:]:
                    if (extra_p, new_pin) not in self.custom_edges:
                        self.custom_edges.append((extra_p, new_pin))

                if nd.tip_name and nd.tip_name not in sub_tpl.nodes:
                    tip_pin = _dedup(nd.tip_name)
                    if nd.rel_offset is not None:
                        t_pos = pos + np.asarray(nd.rel_offset, dtype=np.float64) * (0.65 * ref_h)
                    else:
                        t_pos = pos + np.array([0.0, -0.05 * ref_h, 0.0], dtype=np.float64)
                    self.pins[tip_pin] = [round(float(x), 4) for x in t_pos]
                    created_here.append(tip_pin)
                    if (new_pin, tip_pin) not in self.custom_edges:
                        self.custom_edges.append((new_pin, tip_pin))

            return created_here

        created = _attach_one(pkey, tpl)
        if mirror:
            opp_parent = _mirror_pin_name(pkey)
            target_opp = opp_parent if (opp_parent is not None and opp_parent in self.pins) else pkey
            mir_tpl = tpl.mirror(axis=int(self.symmetry_axis))
            created.extend(_attach_one(target_opp, mir_tpl))
        return created

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pins": {k: [round(float(x), 4) for x in v] for k, v in sorted(self.pins.items())},
            "symmetry_axis": int(self.symmetry_axis),
            "symmetry_center": round(float(self.symmetry_center), 4),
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


def _norm_bone_name(name: str) -> str:
    s = str(name).lower().strip()
    for prefix in ("mixamorig:", "mixamorig_", "bip01_", "bip001_", "def-", "def_", "jnt_", "bone_"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s


def _bone_side(n: str) -> Optional[str]:
    if n.endswith(("_l", ".l", "-l", " left", "_left")) or n.startswith(("left", "l_", "l.")):
        return "l"
    if n.endswith(("_r", ".r", "-r", " right", "_right")) or n.startswith(("right", "r_", "r.")):
        return "r"
    return None


def _strip_bone_side(n: str) -> str:
    for suf in ("_left", "_right", " left", " right", "_l", "_r", ".l", ".r", "-l", "-r"):
        if n.endswith(suf):
            return n[: -len(suf)]
    for pre in ("left_", "right_", "left", "right", "l_", "r_", "l.", "r."):
        if n.startswith(pre) and len(n) > len(pre):
            return n[len(pre):]
    return n


def match_bones_to_template(
    bones: Sequence[Bone],
    template: RigTemplate,
) -> Tuple[Dict[int, str], Dict[str, Bone]]:
    """
    Graph-match existing skeleton ``bones`` against a ``RigTemplate`` graph.

    Combines normalized side-aware alias matching (exact > unambiguous substring)
    with structural ancestry consistency (preferring matches whose parent bone
    aligns with an ancestor in ``template``).

    Returns ``(bone_id_to_node_name, node_name_to_bone)`` as a 1-to-1 assignment.
    """
    bone_meta: Dict[int, Tuple[Bone, Optional[str], str]] = {}
    for b in bones:
        n = _norm_bone_name(b.name)
        side = _bone_side(n)
        base = _strip_bone_side(n).replace("_", "").replace("-", "").replace(".", "").replace(" ", "")
        bone_meta[id(b)] = (b, side, base)

    # Pass 1: Base name/alias compatibility scores for all (bone, template_node) pairs
    name_scores: Dict[Tuple[int, str], float] = {}
    bone_cands: Dict[int, set[str]] = {id(b): set() for b in bones}
    for bid, (_b, b_side, b_base) in bone_meta.items():
        if not b_base:
            continue
        for nkey, node in template.nodes.items():
            if node.side != b_side:
                continue
            best_s = 0.0
            for idx, tok in enumerate(node.aliases):
                if not tok:
                    continue
                if b_base == tok:
                    best_s = max(best_s, 100.0 - idx * 0.5)
                    break
                if tok not in node.exact_only_aliases and tok in b_base:
                    best_s = max(best_s, 50.0 - idx * 0.5)
            if best_s > 0.0:
                name_scores[(bid, nkey)] = best_s
                bone_cands[bid].add(nkey)

    # Pass 2: Structural hierarchy bonus (parent bone matches template parent/ancestor)
    tpl_parents = {k: set(template.parents_of(k)) for k in template.nodes}
    tpl_ancestors = {k: template.ancestors_of(k) for k in template.nodes}
    scored_pairs: List[Tuple[float, int, str]] = []
    for (bid, nkey), base_s in name_scores.items():
        bonus = 0.0
        b_obj = bone_meta[bid][0]
        p_b = b_obj.parent_bone
        if p_b is not None:
            p_cands = bone_cands.get(id(p_b), set())
            if p_cands & tpl_parents[nkey]:
                bonus += 25.0
            elif p_cands & tpl_ancestors[nkey]:
                bonus += 12.0
        scored_pairs.append((base_s + bonus, bid, nkey))

    # Pass 3: Greedy highest-score 1-to-1 matching
    scored_pairs.sort(key=lambda item: -item[0])
    bone_to_node: Dict[int, str] = {}
    node_to_bone: Dict[str, Bone] = {}
    for _score, bid, nkey in scored_pairs:
        if bid in bone_to_node or nkey in node_to_bone:
            continue
        bone_to_node[bid] = nkey
        node_to_bone[nkey] = bone_meta[bid][0]

    return bone_to_node, node_to_bone


def _populate_guides_from_template(
    guides: RigGuideSet,
    template: RigTemplate,
    *,
    mesh_landmarks: Dict[str, np.ndarray],
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    height_mm: float,
    detect_eyes: bool = True,
) -> None:
    """
    Populate ``guides`` directly from a ``RigTemplate`` graph for an unrigged mesh.

    - When ``mesh_landmarks`` is empty (no landmark detector for ``template.landmark_profile``),
      lays out the template's canonical ``rel_offset`` graph and fits it per-axis into
      ``[bbox_min, bbox_max]`` while preserving exact bilateral symmetry.
    - When ``mesh_landmarks`` is populated (from the built-in ``'biped'`` detector or any
      custom scene-registered detector), places detected pins directly and places remaining
      template nodes via ``rel_offset`` (clamped inside ``[bbox_min, bbox_max]``).
    """
    guides.pins.clear()
    guides.custom_edges.clear()
    guides.removed_edges.clear()

    bmin = np.asarray(bbox_min, dtype=np.float64).reshape(3)
    bmax = np.asarray(bbox_max, dtype=np.float64).reshape(3)
    ext = np.maximum(bmax - bmin, 1.0)
    bbox_center = 0.5 * (bmin + bmax)

    active_edges: List[Tuple[str, str]] = []
    active_set: set[Tuple[str, str]] = set()

    def _add_edge(a: str, b: str) -> None:
        if a and b and a != b and a in guides.pins and b in guides.pins and (a, b) not in active_set:
            active_edges.append((a, b))
            active_set.add((a, b))

    if not mesh_landmarks:
        # 1. Build canonical template positions from rel_offset tree
        canon: Dict[str, np.ndarray] = {}
        canon_edges: List[Tuple[str, str]] = []
        for nkey in template.topological_order():
            nd = template.nodes[nkey]
            if nd.metadata.get("optional_in_fill"):
                continue
            if nkey in ("eye_l", "eye_r") and not detect_eyes:
                continue
            parents = [p for p in template.parents_of(nkey) if p in canon]
            if not parents:
                ancs = template.ancestors_of(nkey)
                for a in reversed(template.topological_order()):
                    if a in ancs and a in canon:
                        parents = [a]
                        break
            if parents and nd.rel_offset is not None:
                pos = canon[parents[0]] + np.asarray(nd.rel_offset, dtype=np.float64)
            elif parents:
                pos = canon[parents[0]] + np.array([0.0, 0.0, 0.05], dtype=np.float64)
            else:
                pos = np.zeros(3, dtype=np.float64)
            canon[nkey] = pos
            for p in parents:
                canon_edges.append((p, nkey))

            if nd.tip_name and nd.tip_name not in canon and nd.tip_name not in template.nodes:
                if nd.rel_offset is not None:
                    t_off = np.asarray(nd.rel_offset, dtype=np.float64) * 0.55
                else:
                    t_off = np.array([0.0, -0.05, 0.0], dtype=np.float64)
                canon[nd.tip_name] = pos + t_off
                canon_edges.append((nkey, nd.tip_name))

        if canon:
            pts_arr = np.asarray(list(canon.values()), dtype=np.float64)
            tmin = pts_arr.min(axis=0)
            tmax = pts_arr.max(axis=0)
            t_ext = tmax - tmin

            # Fit per-axis into mesh bbox [bmin, bmax] while preserving exact L<->R symmetry on symmetry_axis
            ax = int(guides.symmetry_axis)
            sym_c = float(bbox_center[ax])
            max_abs_sym = float(np.max(np.abs(pts_arr[:, ax]))) if len(pts_arr) else 1.0
            pad_frac = np.array([0.06, 0.07, 0.05], dtype=np.float64)

            for k, cp in canon.items():
                wp = np.zeros(3, dtype=np.float64)
                for dim in range(3):
                    if dim == ax:
                        if max_abs_sym > 1e-6:
                            half_span = 0.5 * ext[dim] * (1.0 - 2.0 * pad_frac[dim])
                            wp[dim] = sym_c + (cp[dim] / max_abs_sym) * half_span
                        else:
                            wp[dim] = sym_c
                    else:
                        if t_ext[dim] > 1e-6:
                            u = (cp[dim] - tmin[dim]) / t_ext[dim]
                            lo = bmin[dim] + pad_frac[dim] * ext[dim]
                            hi = bmax[dim] - pad_frac[dim] * ext[dim]
                            wp[dim] = lo + u * (hi - lo)
                        else:
                            wp[dim] = bbox_center[dim]
                guides.set_pin(k, wp, mirror=False)

            for a, b in canon_edges:
                _add_edge(a, b)

        guides.removed_edges = [e for e in STANDARD_GUIDE_EDGES if e not in active_set]
        guides.custom_edges = [e for e in active_edges if e not in STANDARD_GUIDE_EDGES]
        return

    for nkey in template.topological_order():
        nd = template.nodes[nkey]
        if nd.metadata.get("optional_in_fill"):
            continue
        if nkey in ("eye_l", "eye_r") and (not detect_eyes or nkey not in mesh_landmarks):
            continue

        # Determine position
        parents = [p for p in template.parents_of(nkey) if p in guides.pins]
        if not parents:
            # Walk up ancestors in case an optional parent (like clavicle_l) was skipped
            ancs = template.ancestors_of(nkey)
            for a in reversed(template.topological_order()):
                if a in ancs and a in guides.pins:
                    parents = [a]
                    break
        if nkey in mesh_landmarks:
            pos = np.asarray(mesh_landmarks[nkey], dtype=np.float64)
        elif parents and nd.rel_offset is not None:
            p_pos = guides.get_pin(parents[0])
            pos = np.clip(p_pos + np.asarray(nd.rel_offset, dtype=np.float64) * height_mm, bmin, bmax)
        elif parents:
            p_pos = guides.get_pin(parents[0])
            pos = np.clip(p_pos + np.array([0.0, 0.0, 0.05 * height_mm], dtype=np.float64), bmin, bmax)
        else:
            pos = np.asarray(bbox_center, dtype=np.float64)

        guides.set_pin(nkey, pos, mirror=False)
        for p in parents:
            _add_edge(p, nkey)

        # Emit tip_name pin whenever tip_name is not already modeled as its own template node
        if nd.tip_name and nd.tip_name not in guides.pins and nd.tip_name not in template.nodes:
            if nd.tip_name in mesh_landmarks:
                t_pos = np.asarray(mesh_landmarks[nd.tip_name], dtype=np.float64)
            elif nd.rel_offset is not None:
                t_pos = np.clip(pos + np.asarray(nd.rel_offset, dtype=np.float64) * (0.65 * height_mm), bmin, bmax)
            else:
                t_pos = np.clip(pos + np.array([0.0, -0.05 * height_mm, 0.0], dtype=np.float64), bmin, bmax)
            guides.set_pin(nd.tip_name, t_pos, mirror=False)
            _add_edge(nkey, nd.tip_name)

    guides.removed_edges = [e for e in STANDARD_GUIDE_EDGES if e not in active_set]
    guides.custom_edges = [e for e in active_edges if e not in STANDARD_GUIDE_EDGES]


def _extract_guides_from_skeleton(
    bones: Sequence[Bone],
    guides: RigGuideSet,
    *,
    template: Optional[Union[RigTemplate, str, Dict[str, Any]]] = None,
    detect_fingers: Optional[bool] = None,
    exact_mode: bool = False,
    mesh_landmarks: Optional[Dict[str, np.ndarray]] = None,
    height_mm: float = 160.0,
    detect_eyes: bool = True,
) -> int:
    """
    Populate Guide Pins by graph-matching an existing skeleton against a ``RigTemplate``.

    1. Matches ALL existing bones (body, limbs, fingers, toes, etc.) to template nodes
       via ``match_bones_to_template``.
    2. Incorporates ALL unmatched extra bones (before, in between, or after matched
       template nodes) in their exact 1:1 parent->child skeleton topology.
    3. When ``exact_mode=False`` (i.e. ``fill_missing_guides=True``), incorporates any
       missing template nodes into the resolved hierarchy (splicing in between matched
       ancestors/descendants or attaching as missing branches).
    """
    if len(bones) < 1:
        return 0

    default_tpl = "humanoid_fingers" if (detect_fingers is None or detect_fingers) else "humanoid"
    tpl = resolve_template(template, default=default_tpl)
    has_tpl_fingers = any(nd.metadata.get("is_finger") for nd in tpl.nodes.values())
    eff_detect_fingers = bool(detect_fingers) if detect_fingers is not None else has_tpl_fingers

    saved_landmarks: Dict[str, np.ndarray] = dict(mesh_landmarks or {})
    if not saved_landmarks:
        for k, v in guides.pins.items():
            saved_landmarks[k] = np.asarray(v, dtype=np.float64).reshape(3)

    guides.pins.clear()
    guides.custom_edges.clear()
    guides.removed_edges.clear()

    # 1. Graph-match ALL existing bones against the template
    bone_to_node, _node_to_bone = match_bones_to_template(bones, tpl)

    # 2. Assign canonical pin names & head positions to ALL existing bones (matched + extra)
    def _depth(bn: Bone) -> int:
        d = 0
        cur = bn.parent_bone
        while cur is not None and d < 64:
            d += 1
            cur = cur.parent_bone
        return d

    ordered_bones = sorted(bones, key=_depth)
    bone_pin: Dict[int, str] = {}
    count = 0

    for b in ordered_bones:
        matched_node = bone_to_node.get(id(b))
        if matched_node is not None:
            nd = tpl.nodes[matched_node]
            pin_name = nd.name
            # Separate Toe bone maps its tip (world_tail) to toe_l/r
            pt = b.world_tail if nd.metadata.get("is_toe_bone") else b.world_head
        else:
            raw_name = str(b.name).strip().lower().replace(" ", "_")
            pin_name = raw_name or "bone"
            if pin_name in guides.pins:
                idx = 1
                while f"{pin_name}_{idx}" in guides.pins:
                    idx += 1
                pin_name = f"{pin_name}_{idx}"
            pt = b.world_head

        guides.set_pin(pin_name, pt, mirror=False)
        bone_pin[id(b)] = pin_name
        count += 1

    # 3. Build exact 1:1 parent->child edges from the actual skeleton hierarchy
    active_edges: List[Tuple[str, str]] = []
    active_set: set[Tuple[str, str]] = set()

    def _add_edge(a: str, b: str) -> None:
        if a and b and a != b and a in guides.pins and b in guides.pins and (a, b) not in active_set:
            active_edges.append((a, b))
            active_set.add((a, b))

    def _remove_edge(a: str, b: str) -> None:
        if (a, b) in active_set:
            active_set.remove((a, b))
            active_edges[:] = [e for e in active_edges if e != (a, b)]

    for b in ordered_bones:
        cur_pin = bone_pin.get(id(b))
        p_b = b.parent_bone
        if cur_pin and p_b is not None and id(p_b) in bone_pin:
            _add_edge(bone_pin[id(p_b)], cur_pin)

    # 4. Add leaf tip pins for leaf bones (both template-matched with tip_name and extra leaf bones)
    for b in ordered_bones:
        if b.child_bones:
            continue
        length = float(np.linalg.norm(np.asarray(b.world_tail, dtype=np.float64) - np.asarray(b.world_head, dtype=np.float64)))
        if length <= 1e-3:
            continue

        cur_pin = bone_pin[id(b)]
        matched_node = bone_to_node.get(id(b))
        if matched_node is not None:
            nd = tpl.nodes[matched_node]
            if nd.metadata.get("is_toe_bone"):
                continue  # Already placed at world_tail
            tip_name = nd.tip_name
            if tip_name and tip_name not in guides.pins:
                if not exact_mode and eff_detect_fingers and tip_name in ("hand_l", "hand_r"):
                    # Leaf Hand bone spans wrist->fingertips: place palm pin at 40% so missing fingers radiate forward
                    h_head = np.asarray(b.world_head, dtype=np.float64)
                    h_tail = np.asarray(b.world_tail, dtype=np.float64)
                    tip_pt = h_head + 0.40 * (h_tail - h_head)
                else:
                    tip_pt = b.world_tail
                guides.set_pin(tip_name, tip_pt, mirror=False)
                _add_edge(cur_pin, tip_name)
                count += 1
        else:
            tip_name = f"{cur_pin}_tip"
            if cur_pin.endswith("_l"):
                tip_name = f"{cur_pin[:-2]}_tip_l"
            elif cur_pin.endswith("_r"):
                tip_name = f"{cur_pin[:-2]}_tip_r"
            if tip_name not in guides.pins:
                guides.set_pin(tip_name, b.world_tail, mirror=False)
                _add_edge(cur_pin, tip_name)
                count += 1

    # 5. When fill_missing_guides=True (exact_mode=False), incorporate missing template nodes
    if not exact_mode:
        if guides.pins:
            existing_pts = np.asarray(list(guides.pins.values()), dtype=np.float64)
            ref_center = np.mean(existing_pts, axis=0)
        else:
            ref_center = np.zeros(3, dtype=np.float64)

        for nkey in tpl.topological_order():
            if nkey in guides.pins:
                continue
            nd = tpl.nodes[nkey]
            if nd.metadata.get("optional_in_fill"):
                continue
            if nd.metadata.get("is_finger") and not eff_detect_fingers:
                continue
            if nkey in ("eye_l", "eye_r") and (not detect_eyes or nkey not in saved_landmarks):
                continue

            # Find nearest placed ancestor in template (prefer direct parent)
            placed_parent: Optional[str] = None
            for p in tpl.parents_of(nkey):
                if p in guides.pins:
                    placed_parent = p
                    break
            if placed_parent is None:
                ancs = tpl.ancestors_of(nkey)
                for a in reversed(tpl.topological_order()):
                    if a in ancs and a in guides.pins:
                        placed_parent = a
                        break

            # Find any placed descendants in template (for splicing in between)
            desc_set = set(tpl.descendants_of(nkey, include_self=False))
            placed_desc = [d for d in desc_set if d in guides.pins]

            # Compute position for missing node
            if nkey in saved_landmarks:
                pos = np.asarray(saved_landmarks[nkey], dtype=np.float64)
            elif placed_parent is not None and placed_desc:
                pos = 0.5 * (guides.get_pin(placed_parent) + guides.get_pin(placed_desc[0]))
            elif placed_parent is not None and nd.rel_offset is not None:
                pos = guides.get_pin(placed_parent) + np.asarray(nd.rel_offset, dtype=np.float64) * height_mm
            elif placed_parent is not None:
                pos = guides.get_pin(placed_parent) + np.array([0.0, 0.0, 0.05 * height_mm], dtype=np.float64)
            else:
                pos = ref_center

            guides.set_pin(nkey, pos, mirror=False)

            if placed_parent is not None:
                spliced = False
                for d_pin in placed_desc:
                    if (placed_parent, d_pin) in active_set:
                        _remove_edge(placed_parent, d_pin)
                        _add_edge(placed_parent, nkey)
                        _add_edge(nkey, d_pin)
                        spliced = True
                if not spliced:
                    _add_edge(placed_parent, nkey)

            # Emit tip_name pin whenever tip_name is not already modeled as its own template node
            if nd.tip_name and nd.tip_name not in guides.pins and nd.tip_name not in tpl.nodes:
                if nd.tip_name in saved_landmarks:
                    t_pos = np.asarray(saved_landmarks[nd.tip_name], dtype=np.float64)
                elif nd.rel_offset is not None:
                    t_pos = pos + np.asarray(nd.rel_offset, dtype=np.float64) * (0.65 * height_mm)
                else:
                    t_pos = pos + np.array([0.0, -0.05 * height_mm, 0.0], dtype=np.float64)
                guides.set_pin(nd.tip_name, t_pos, mirror=False)
                _add_edge(nkey, nd.tip_name)

    # 6. Sync RigGuideSet edges so get_all_edges() matches active_edges exactly
    guides.removed_edges = [e for e in STANDARD_GUIDE_EDGES if e not in active_set]
    guides.custom_edges = [e for e in active_edges if e not in STANDARD_GUIDE_EDGES]

    # Update symmetry center from existing skeleton midline / bilateral pairs
    ax = int(guides.symmetry_axis)
    sym_samples: List[float] = []
    for mid_k in ("pelvis", "chest", "neck", "cephalothorax"):
        p = guides.get_pin(mid_k)
        if p is not None:
            sym_samples.append(float(p[ax]))
    for pair_base in ("shoulder", "hip", "frontupper", "backupper", "leg1_coxa"):
        pl = guides.get_pin(f"{pair_base}_l")
        pr = guides.get_pin(f"{pair_base}_r")
        if pl is not None and pr is not None:
            sym_samples.append(0.5 * (float(pl[ax]) + float(pr[ax])))
    if sym_samples:
        guides.symmetry_center = float(np.median(sym_samples))

    guides.metadata["template"] = tpl.name
    guides.metadata["bone_to_pin"] = {str(b.name): bone_pin[id(b)] for b in ordered_bones if id(b) in bone_pin}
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


def auto_detect_guides(
    mesh_or_group: Any,
    *,
    symmetry_axis: int = 0,
    detect_fingers: Optional[bool] = None,
    detect_eyes: bool = True,
    prefer_existing_skeleton: bool = True,
    fill_missing_guides: bool = False,
    template: Optional[Union[RigTemplate, str, Dict[str, Any]]] = None,
    scene: Optional[Any] = None,
) -> RigGuideSet:
    """
    Analyze a mesh (or rigged character) and return a populated ``RigGuideSet`` using
    composable ``RigTemplate`` graph matching and modular ``LANDMARK_DETECTORS``.
    """
    meshes, all_v, all_f = _combine_mesh_geometry(mesh_or_group)
    if len(all_v) == 0:
        raise ValueError("Cannot auto-detect rig guides on an empty mesh.")

    primary_mesh = max(meshes, key=lambda m: getattr(m, "vertex_count", 0)) if meshes else mesh_or_group
    bmin = all_v.min(axis=0)
    bmax = all_v.max(axis=0)
    ext = bmax - bmin
    H = max(float(ext[2]), 1.0)
    sym_x = float(0.5 * (bmin[0] + bmax[0]))

    default_tpl_name = "humanoid_fingers" if (detect_fingers is None or detect_fingers) else "humanoid"
    resolved_tpl = resolve_template(template, default=default_tpl_name)
    has_tpl_fingers = any(nd.metadata.get("is_finger") for nd in resolved_tpl.nodes.values())
    eff_detect_fingers = bool(detect_fingers) if detect_fingers is not None else has_tpl_fingers

    ctx = LandmarkContext(
        mesh_or_group=mesh_or_group,
        meshes=meshes,
        primary_mesh=primary_mesh,
        all_v=all_v,
        all_f=all_f,
        bbox_min=bmin,
        bbox_max=bmax,
        height_mm=H,
        symmetry_axis=int(symmetry_axis),
        symmetry_center=sym_x,
        detect_eyes=bool(detect_eyes),
        detect_fingers=eff_detect_fingers,
        template=resolved_tpl,
    )

    guides = RigGuideSet(
        symmetry_axis=int(symmetry_axis),
        symmetry_center=sym_x,
        metadata={"height_mm": round(H, 3), "facing_sign_y": -1.0},
    )

    existing_bones = _collect_existing_bones(mesh_or_group) if prefer_existing_skeleton else []
    extracted_from_skeleton = False
    mesh_landmarks: Dict[str, np.ndarray] = {}

    # Run all modular landmark detectors required by the template (supports mixed/hybrid templates!)
    if len(existing_bones) == 0 or fill_missing_guides:
        mesh_landmarks = detect_landmarks_for_template(ctx, scene=scene)
        guides.metadata.update({k: v for k, v in ctx.metadata.items() if not str(k).startswith("_")})

    if len(existing_bones) >= 1:
        # Re-anchor finger landmarks to the skeleton's hand bone when filling missing fingers
        if eff_detect_fingers and fill_missing_guides:
            _b_to_n, n_to_b = match_bones_to_template(existing_bones, resolved_tpl)
            hand_b = n_to_b.get("wrist_l")
            if hand_b is not None:
                h_head = np.asarray(hand_b.world_head, dtype=np.float64)
                h_tail = np.asarray(hand_b.world_tail, dtype=np.float64)
                h_palm = h_head + 0.40 * (h_tail - h_head)
                if float(np.linalg.norm(h_palm - h_head)) > 0.005 * H:
                    try:
                        f_l = _detect_hand_fingers(
                            primary_mesh,
                            all_v,
                            h_head,
                            h_palm,
                            height_mm=H,
                            facing_sign=float(guides.metadata.get("facing_sign_y", -1.0)),
                        )
                        ax_i = int(symmetry_axis)
                        for fname, jpts in (f_l or {}).items():
                            f_low = fname.lower()
                            for idx_j, pt in enumerate(jpts):
                                p_arr = np.asarray(pt, dtype=np.float64).reshape(3)
                                mesh_landmarks[f"finger_{f_low}_{idx_j}_l"] = p_arr
                                mir = p_arr.copy()
                                mir[ax_i] = 2.0 * sym_x - mir[ax_i]
                                mesh_landmarks[f"finger_{f_low}_{idx_j}_r"] = mir
                    except Exception:
                        pass

        extracted = _extract_guides_from_skeleton(
            existing_bones,
            guides,
            template=resolved_tpl,
            detect_fingers=eff_detect_fingers,
            exact_mode=not fill_missing_guides,
            mesh_landmarks=mesh_landmarks,
            height_mm=H,
            detect_eyes=detect_eyes,
        )
        if extracted > 0:
            extracted_from_skeleton = True
            guides.metadata["source"] = "existing_skeleton"
            guides.metadata["extracted_bone_pins"] = int(extracted)
            guides.metadata["fill_missing_guides"] = bool(fill_missing_guides)

    if not extracted_from_skeleton:
        _populate_guides_from_template(
            guides,
            resolved_tpl,
            mesh_landmarks=mesh_landmarks,
            bbox_min=bmin,
            bbox_max=bmax,
            height_mm=H,
            detect_eyes=detect_eyes,
        )
        # Hard invariant: no auto-detected guide pin should float outside the mesh,
        # followed by template-driven SDF medial-ridge centering for all nodes with
        # `center_on_sdf=True` (torso, spine, chest, neck, limbs, wings, tails, etc.).
        from .landmarks.branch_guided import get_or_build_branch_tree
        try:
            clamp_tree = get_or_build_branch_tree(ctx)
            tol_mm = clamp_tree.pitch_mm * 0.5
            for pk, pv in list(guides.pins.items()):
                if pk.startswith("finger_"):
                    continue
                p_arr = np.asarray(pv, dtype=np.float64).reshape(3)
                if clamp_tree.distance_outside(p_arr) > tol_mm:
                    guides.set_pin(pk, clamp_tree.clamp_point_inside(p_arr), mirror=False)

            # Universal SDF medial-ridge centering pass guided by template node flags
            from .landmarks import BUILTIN_LANDMARK_PROFILES

            sym_ax = int(guides.symmetry_axis)
            sym_c = float(guides.symmetry_center)
            pitch = float(clamp_tree.pitch_mm)
            orig_pins = {k: np.asarray(v, dtype=np.float64).reshape(3) for k, v in guides.pins.items()}
            for nk, nd in resolved_tpl.nodes.items():
                if not nd.center_on_sdf or nk.startswith("finger_") or nk not in orig_pins:
                    continue
                eff_prof = str(nd.landmark_profile or resolved_tpl.landmark_profile or "branch_guided").strip().lower()
                if eff_prof not in BUILTIN_LANDMARK_PROFILES:
                    continue
                p_arr = orig_pins[nk]
                if not clamp_tree.is_inside(p_arr):
                    continue
                # Compute local bone tangent from template parent/child pins so pins center
                # strictly in their cross-section without sliding along the bone axis.
                parents = [p for p in resolved_tpl.parents_of(nk) if p in orig_pins]
                children = [c for c in resolved_tpl.children_of(nk) if c in orig_pins]
                # Prefer same-side (or midline) primary child for tangent direction
                prim_child: Optional[str] = None
                for c in children:
                    if resolved_tpl.nodes[c].side == nd.side:
                        prim_child = c
                        break
                if prim_child is None and children:
                    prim_child = children[0]
                if prim_child is None and nd.tip_name and nd.tip_name in orig_pins:
                    prim_child = nd.tip_name

                is_lateral_socket = False
                tang: Optional[np.ndarray] = None
                if parents and prim_child is not None:
                    p_nd = resolved_tpl.nodes.get(parents[0])
                    if p_nd is not None and p_nd.side == nd.side:
                        tang = orig_pins[prim_child] - orig_pins[parents[0]]
                    else:
                        is_lateral_socket = nd.side in ("l", "r") and (p_nd is None or p_nd.side is None)
                        tang = orig_pins[prim_child] - p_arr
                elif prim_child is not None:
                    tang = orig_pins[prim_child] - p_arr
                elif parents:
                    tang = p_arr - orig_pins[parents[0]]

                if tang is None or float(np.linalg.norm(tang)) < 1e-6:
                    continue

                nid = clamp_tree.nearest_node(p_arr)
                local_rad = float(clamp_tree.nodes[nid].radius_mm) if (nid is not None and nid in clamp_tree.nodes) else pitch
                cap = min(1.4 * pitch, max(0.7 * pitch, 0.55 * local_rad))
                centered = clamp_tree.center_point_on_sdf_ridge(p_arr, tangent=tang, max_travel_mm=cap)

                # Keep midline pins cleanly on the symmetry plane, and prevent lateral body-rim
                # sockets (hip/shoulder/coxa) from getting sucked inward into the thicker torso.
                if nd.side is None and abs(float(p_arr[sym_ax]) - sym_c) <= 0.5 * pitch:
                    centered[sym_ax] = sym_c
                    if not clamp_tree.is_inside(centered):
                        continue
                elif is_lateral_socket:
                    centered[sym_ax] = p_arr[sym_ax]
                    if not clamp_tree.is_inside(centered):
                        continue

                guides.set_pin(nk, centered, mirror=False)
        except Exception:
            pass

        # Exact triangle-mesh SDF inward pull for any pin sitting slightly outside the surface
        # (coarse dilated voxel occupancy can leave limb/tip pins 0.5–2 mm outside thin tubes/paws).
        try:
            if len(all_v) > 0 and len(all_f) > 0:
                from ..sdf.mesh_sdf import TriangleMeshSDF

                sdf_eval = TriangleMeshSDF(all_v.astype(np.float32), all_f.astype(np.int32))
                if sdf_eval.is_watertight:
                    check_keys = [pk for pk in guides.pins.keys() if not pk.startswith("finger_")]
                    if check_keys:
                        pts_arr = np.asarray([guides.pins[pk] for pk in check_keys], dtype=np.float64).reshape(-1, 3)
                        sds = np.asarray(sdf_eval(pts_arr.astype(np.float32)), dtype=np.float64).reshape(-1)
                        out_indices = [i for i, sd in enumerate(sds) if sd > 0.1]
                        if out_indices:
                            eps = 0.25
                            axes = np.eye(3, dtype=np.float64) * eps
                            for _ in range(2):
                                still_out = []
                                for idx in out_indices:
                                    p = pts_arr[idx]
                                    sd = float(sds[idx])
                                    probe = np.vstack([p + axes, p - axes]).astype(np.float32)
                                    pv = np.asarray(sdf_eval(probe), dtype=np.float64).reshape(6)
                                    grad = (pv[:3] - pv[3:]) / (2.0 * eps)
                                    gn = float(np.linalg.norm(grad))
                                    if gn < 1e-6:
                                        continue
                                    step = sd + min(0.8, max(0.25, 0.25 * sd))
                                    cand = p - (grad / gn) * step
                                    cand_sd = float(np.asarray(sdf_eval(cand.reshape(1, 3).astype(np.float32))).reshape(-1)[0])
                                    if cand_sd < sd:
                                        pts_arr[idx] = cand
                                        sds[idx] = cand_sd
                                        guides.set_pin(check_keys[idx], cand, mirror=False)
                                        if cand_sd > 0.1:
                                            still_out.append(idx)
                                out_indices = still_out
                                if not out_indices:
                                    break
        except Exception:
            pass
        guides.metadata["source"] = "template" if template is not None else "mesh"
        guides.metadata["template"] = resolved_tpl.name

    guides.metadata["node_specs"] = resolved_tpl.export_build_specs()
    if resolved_tpl.root:
        guides.metadata["root_pin"] = resolved_tpl.root
    if isinstance(ctx.metadata.get("_branch_shapes"), dict):
        guides.metadata["branch_shapes"] = dict(ctx.metadata["_branch_shapes"])

    return guides


auto_detect_humanoid_guides = auto_detect_guides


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


def _humanize_pin_bone_name(pin: str) -> str:
    """Convert a guide pin name (e.g. ``leg1_coxa_l``, ``tail_01``) to a clean Bone name."""
    parts = [p for p in str(pin).strip().lower().split("_") if p]
    if not parts:
        return "Bone"
    return "_".join(p.upper() if p in ("l", "r") else p.capitalize() for p in parts)


def _bone_name_for_pin(pin: str, *, node_specs: Dict[str, Dict[str, Any]], existing: Dict[str, Bone]) -> str:
    """Resolve Bone name from ``node_specs[pin]['bone_name']`` (or humanized pin name), deduplicated."""
    pin_l = str(pin).strip().lower()
    spec = node_specs.get(pin_l) or {}
    cand = str(spec.get("bone_name") or "").strip() or _humanize_pin_bone_name(pin_l)
    if cand not in existing:
        return cand
    idx = 2
    while f"{cand}_{idx}" in existing:
        idx += 1
    return f"{cand}_{idx}"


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
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> AutoRigResult:
    """
    Universal, zero-hardcode graph-driven rig builder: constructs a hierarchical ``Bone``
    skeleton directly from ``guides.get_all_edges()`` and per-node specs carried from
    the ``RigTemplate`` (supporting humanoids, quadrupeds, arachnids, hybrids, and custom
    hand-edited guide graphs), orients hinge groups & digits, mirrors L->R symmetry,
    binds skin weights, and runs ``verify_rig``.
    """
    import time
    t0 = time.perf_counter()

    def _report(frac: float, stage: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(float(max(0.0, min(1.0, frac))), stage)
            except Exception:
                pass

    _report(0.02, "Building skeleton...")
    meshes, all_v, _ = _combine_mesh_geometry(mesh_or_group)
    H = float(guides.metadata.get("height_mm", 170.0))
    if H <= 1.0 and len(all_v) > 0:
        H = max(1.0, float(all_v[:, 2].max() - all_v[:, 2].min()))
    facing_sign = float(guides.metadata.get("facing_sign_y", -1.0))
    fwd = np.array([0.0, facing_sign, 0.0], dtype=np.float64)

    node_specs: Dict[str, Dict[str, Any]] = dict(guides.metadata.get("node_specs") or {})
    if not node_specs and guides.metadata.get("template"):
        try:
            node_specs = resolve_template(guides.metadata["template"]).export_build_specs()
        except Exception:
            node_specs = {}

    all_edges = list(guides.get_all_edges())
    if not include_fingers:
        all_edges = [
            (a, b) for a, b in all_edges
            if not str(a).lower().startswith("finger_") and not str(b).lower().startswith("finger_")
        ]

    children_of: Dict[str, List[str]] = {}
    parents_of: Dict[str, List[str]] = {}
    for a, b in all_edges:
        ak, bk = str(a).lower(), str(b).lower()
        if ak == bk or ak not in guides.pins or bk not in guides.pins:
            continue
        children_of.setdefault(ak, [])
        if bk not in children_of[ak]:
            children_of[ak].append(bk)
        parents_of.setdefault(bk, [])
        if ak not in parents_of[bk]:
            parents_of[bk].append(ak)

    # Identify graph root(s), prioritizing the template's declared root_pin if present
    root_pins = [p for p in guides.pins if not parents_of.get(p) and (children_of.get(p) or len(guides.pins) == 1)]
    if not root_pins and guides.pins:
        root_pins = [next(iter(guides.pins))]
    pref_root = str(guides.metadata.get("root_pin") or "").strip().lower()
    if pref_root and pref_root in root_pins:
        root_pins.remove(pref_root)
        root_pins.insert(0, pref_root)

    def _side_of_pin(p: str) -> Optional[str]:
        if p.endswith("_l"):
            return "l"
        if p.endswith("_r"):
            return "r"
        return None

    def _seg_radius(p0: np.ndarray, p1: np.ndarray, pin_name: str) -> float:
        seg_len = float(np.linalg.norm(p1 - p0))
        if pin_name.startswith("finger_"):
            return max(0.15, min(0.004 * H, 0.14 * seg_len))
        return max(0.35, min(0.022 * H, 0.14 * seg_len))

    def _bend_hint(pin_name: str) -> Tuple[Optional[Sequence[float]], Optional[Sequence[float]]]:
        spec = node_specs.get(pin_name) or {}
        if spec.get("bend_axis") is not None:
            return spec["bend_axis"], None
        if spec.get("bend_direction") is not None:
            return None, spec["bend_direction"]
        return None, fwd

    bones: Dict[str, Bone] = {}
    bone_to_pin: Dict[str, str] = {}
    hinge_groups: Dict[str, List[Tuple[Bone, Dict[str, Any]]]] = {}
    digit_parents: List[Bone] = []
    root_bones: List[Bone] = []
    visited_pins: set[str] = set()

    def _create_bone(
        name: str,
        head: np.ndarray,
        tail: np.ndarray,
        parent: Optional[Bone],
        pin_name: str,
    ) -> Bone:
        r = _seg_radius(head, tail, pin_name)
        b_axis, b_dir = _bend_hint(pin_name)
        if parent is None:
            bn = Bone.from_points(name, head, tail, radius=r, bend_axis=b_axis, bend_direction=b_dir)
            root_bones.append(bn)
        else:
            bn = parent.add_child_bone_world(name, head, tail, radius=r, bend_axis=b_axis, bend_direction=b_dir)
        bones[name] = bn
        bone_to_pin[name] = pin_name
        spec = node_specs.get(pin_name) or {}
        hg = spec.get("hinge_group")
        if hg:
            hinge_groups.setdefault(str(hg), []).append((bn, spec))
        if spec.get("orient_digits"):
            digit_parents.append(bn)
        return bn

    def _build_from_pin(u: str, parent_bone: Optional[Bone]) -> None:
        if u in visited_pins:
            return
        visited_pins.add(u)
        pu = guides.get_pin(u)
        if pu is None:
            return
        kids = [c for c in children_of.get(u, []) if c not in visited_pins]
        if not kids:
            return

        u_spec = node_specs.get(u) or {}
        u_tip = u_spec.get("tip_name")
        u_side = _side_of_pin(u)

        if len(kids) == 1:
            primary_c: Optional[str] = kids[0]
            other_kids: List[str] = []
        else:
            same_side = [c for c in kids if _side_of_pin(c) == u_side]
            if u_tip and u_tip in kids:
                primary_c = u_tip
            elif f"{u}_tip" in kids:
                primary_c = f"{u}_tip"
            elif same_side:
                primary_c = same_side[0]
            else:
                primary_c = None
            other_kids = [c for c in kids if c != primary_c]

        cur_bone = parent_bone
        if primary_c is not None:
            pc = guides.get_pin(primary_c)
            if pc is not None and float(np.linalg.norm(pc - pu)) > 1e-3:
                bname = _bone_name_for_pin(u, node_specs=node_specs, existing=bones)
                cur_bone = _create_bone(bname, pu, pc, parent_bone, u)
            if children_of.get(primary_c):
                _build_from_pin(primary_c, cur_bone)
            else:
                visited_pins.add(primary_c)

        for c in other_kids:
            pc = guides.get_pin(c)
            if pc is None:
                continue
            c_spec = node_specs.get(c) or {}
            c_kids = [gc for gc in children_of.get(c, []) if gc not in visited_pins]
            if c_kids:
                branch_parent = cur_bone
                bridge_name = c_spec.get("bridge_bone_name")
                if bridge_name and float(np.linalg.norm(pc - pu)) > 1e-3 and bridge_name not in bones:
                    branch_parent = _create_bone(str(bridge_name), pu, pc, cur_bone, c)
                elif "_child_" in c and float(np.linalg.norm(pc - pu)) > 1e-3:
                    bname = _bone_name_for_pin(c, node_specs=node_specs, existing=bones)
                    branch_parent = _create_bone(bname, pu, pc, cur_bone, c)
                    visited_pins.add(c)
                    for gc in c_kids:
                        pgc = guides.get_pin(gc)
                        if pgc is not None and float(np.linalg.norm(pgc - pc)) > 1e-3:
                            gc_name = _bone_name_for_pin(gc, node_specs=node_specs, existing=bones)
                            gc_bone = _create_bone(gc_name, pc, pgc, branch_parent, gc)
                            if children_of.get(gc):
                                _build_from_pin(gc, gc_bone)
                            else:
                                visited_pins.add(gc)
                    continue
                _build_from_pin(c, branch_parent)
            else:
                visited_pins.add(c)
                leaf_frac = c_spec.get("leaf_length_frac")
                if leaf_frac is not None:
                    bname = _bone_name_for_pin(c, node_specs=node_specs, existing=bones)
                    _create_bone(bname, pc, pc + fwd * (float(leaf_frac) * H), cur_bone, c)
                elif float(np.linalg.norm(pc - pu)) > 1e-3:
                    bname = _bone_name_for_pin(c, node_specs=node_specs, existing=bones)
                    _create_bone(bname, pu, pc, cur_bone, c)

    for rp in root_pins:
        _build_from_pin(rp, None)

    if not root_bones:
        raise ValueError("Cannot build rig: guide set contains no valid bone segments.")

    root = root_bones[0]
    for extra_root in root_bones[1:]:
        root.add_child(extra_root)

    # Orient hinge chains & hand digits declared by template node_specs (falling back to
    # Stage 2 Hessian plane/cross-section bend_normal when available), then mirror L -> R
    _report(0.10, "Orienting joints...")
    branch_shapes: Dict[str, Any] = dict(guides.metadata.get("branch_shapes") or {})
    if orient_hinges:
        for _hg_name, entries in hinge_groups.items():
            if len(entries) >= 2:
                chain_bones = [bn for bn, _ in entries]
                first_spec = entries[0][1]
                b_ax = first_spec.get("bend_axis")
                b_dir = first_spec.get("bend_direction")
                if b_ax is None and b_dir is None:
                    # Check Stage 2 Hessian bend_normal for this limb's root pin
                    for pin_k, sh_info in branch_shapes.items():
                        if isinstance(sh_info, dict) and sh_info.get("bend_normal") is not None:
                            if pin_k == _hg_name or (first_spec.get("bone_name") and str(first_spec["bone_name"]).lower().startswith(pin_k.split("_")[0])):
                                b_ax = sh_info["bend_normal"]
                                break
                if b_ax is not None:
                    Bone.orient_chain_hinges(chain_bones, bend_axis=b_ax)
                else:
                    Bone.orient_chain_hinges(chain_bones, bend_direction=b_dir if b_dir is not None else fwd)
        for dp in digit_parents:
            if dp.child_bones:
                Bone.orient_hand_digits(dp)
        for bname, bn in list(bones.items()):
            if bname.endswith("_L"):
                p_bn = bn.parent_bone
                if p_bn is None or not p_bn.name.endswith("_L"):
                    if (bname[:-2] + "_R") in bones:
                        try:
                            bn.mirror_to_opposite(
                                axis=int(guides.symmetry_axis),
                                center=float(guides.symmetry_center),
                                recursive=True,
                            )
                        except Exception:
                            pass

    root.capture_rest_pose(recursive=True)
    bone_list = root.skeleton_bones

    # Skin all target meshes
    _report(0.14, "Computing skin weights...")
    bindings: List[SkinBinding] = []
    valid_meshes = [m for m in meshes if getattr(m, "vertex_count", 0) > 0]
    total_verts = float(sum(max(1, int(getattr(m, "vertex_count", 1))) for m in valid_meshes)) or 1.0
    done_verts = 0.0
    n_valid = len(valid_meshes)
    for mi, m in enumerate(valid_meshes):
        v_cnt = float(max(1, int(getattr(m, "vertex_count", 1))))
        span_lo = 0.14 + 0.74 * (done_verts / total_verts)
        span_hi = 0.14 + 0.74 * ((done_verts + v_cnt) / total_verts)
        m_name = str(getattr(m, "name", f"mesh_{mi + 1}"))
        stage_lbl = f"Skinning {m_name} ({mi + 1}/{n_valid})..." if n_valid > 1 else f"Skinning {m_name}..."
        _report(span_lo, stage_lbl)

        def _mesh_progress(
            f: float,
            _lo: float = span_lo,
            _hi: float = span_hi,
            _lbl: str = stage_lbl,
        ) -> None:
            _report(_lo + (_hi - _lo) * float(max(0.0, min(1.0, f))), _lbl)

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
            progress_cb=_mesh_progress if progress_cb is not None else None,
        )
        b = root.skin(m, bones=bone_list, weights=W, skin_method=skin_method)
        bindings.append(b)
        done_verts += v_cnt
        _report(span_hi, stage_lbl)

    report = None
    if verify:
        _report(0.90, "Verifying rig...")
        report = verify_rig(
            mesh_or_group,
            bones=bone_list,
            symmetry_axis=int(guides.symmetry_axis),
            symmetry_center=float(guides.symmetry_center),
        )

    _report(1.0, "Done")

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
