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
    bbox_center: np.ndarray,
    height_mm: float,
    detect_eyes: bool = True,
) -> None:
    """
    Populate ``guides`` directly from a ``RigTemplate`` graph for an unrigged mesh.
    Uses ``mesh_landmarks`` wherever a template node matches a detected landmark,
    and places remaining nodes relative to their placed parent using ``rel_offset``.
    """
    guides.pins.clear()
    guides.custom_edges.clear()
    guides.removed_edges.clear()

    active_edges: List[Tuple[str, str]] = []
    active_set: set[Tuple[str, str]] = set()

    def _add_edge(a: str, b: str) -> None:
        if a and b and a != b and a in guides.pins and b in guides.pins and (a, b) not in active_set:
            active_edges.append((a, b))
            active_set.add((a, b))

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
            pos = p_pos + np.asarray(nd.rel_offset, dtype=np.float64) * height_mm
        elif parents:
            p_pos = guides.get_pin(parents[0])
            pos = p_pos + np.array([0.0, 0.0, 0.05 * height_mm], dtype=np.float64)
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
                t_pos = pos + np.asarray(nd.rel_offset, dtype=np.float64) * (0.65 * height_mm)
            else:
                t_pos = pos + np.array([0.0, -0.05 * height_mm, 0.0], dtype=np.float64)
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


def auto_detect_humanoid_guides(
    mesh_or_group: Any,
    *,
    symmetry_axis: int = 0,
    detect_fingers: Optional[bool] = None,
    detect_eyes: bool = True,
    prefer_existing_skeleton: bool = True,
    fill_missing_guides: bool = False,
    template: Optional[Union[RigTemplate, str, Dict[str, Any]]] = None,
) -> RigGuideSet:
    """
    Analyze a mesh (or rigged character) and return a populated ``RigGuideSet`` using
    composable ``RigTemplate`` graph matching.

    When ``template`` is provided (a ``RigTemplate``, built-in name like ``'quadruped'``,
    ``'arachnid'``, ``'centaur'``, or serialized dict), existing bones are graph-matched
    against that template, extra bones are preserved 1:1, and missing template nodes are
    incorporated when ``fill_missing_guides=True`` (or laid out directly on unrigged meshes).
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

    # 9. Resolve template and compute finger mesh landmarks when template has finger nodes
    default_tpl_name = "humanoid_fingers" if (detect_fingers is None or detect_fingers) else "humanoid"
    resolved_tpl = resolve_template(
        template,
        default=default_tpl_name,
    )
    has_tpl_fingers = any(nd.metadata.get("is_finger") for nd in resolved_tpl.nodes.values())
    eff_detect_fingers = bool(detect_fingers) if detect_fingers is not None else has_tpl_fingers

    mesh_landmarks: Dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=np.float64).reshape(3)
        for k, v in guides.pins.items()
    }
    bbox_center = 0.5 * (bmin + bmax)

    def _populate_finger_landmarks(w_l: np.ndarray, h_l: np.ndarray, sym_center: float) -> None:
        if float(np.linalg.norm(h_l - w_l)) <= 0.005 * H:
            return
        try:
            f_l = _detect_hand_fingers(
                primary_mesh,
                all_v,
                w_l,
                h_l,
                height_mm=H,
                facing_sign=facing_sign,
            )
        except Exception:
            return
        ax_i = int(symmetry_axis)
        for fname, jpts in (f_l or {}).items():
            f_low = fname.lower()
            for idx_j, pt in enumerate(jpts):
                p_arr = np.asarray(pt, dtype=np.float64).reshape(3)
                mesh_landmarks[f"finger_{f_low}_{idx_j}_l"] = p_arr
                mir = p_arr.copy()
                mir[ax_i] = 2.0 * sym_center - mir[ax_i]
                mesh_landmarks[f"finger_{f_low}_{idx_j}_r"] = mir

    existing_bones = _collect_existing_bones(mesh_or_group) if prefer_existing_skeleton else []
    extracted_from_skeleton = False

    if len(existing_bones) >= 1:
        # Pre-compute finger landmarks anchored to the skeleton's hand bone if fill_missing_guides is on
        if eff_detect_fingers and fill_missing_guides:
            b_to_n, n_to_b = match_bones_to_template(existing_bones, resolved_tpl)
            hand_b = n_to_b.get("wrist_l")
            if hand_b is not None:
                h_head = np.asarray(hand_b.world_head, dtype=np.float64)
                h_tail = np.asarray(hand_b.world_tail, dtype=np.float64)
                _populate_finger_landmarks(h_head, h_head + 0.40 * (h_tail - h_head), sym_x)
            else:
                _populate_finger_landmarks(wrist_l, hand_l, sym_x)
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
        if eff_detect_fingers:
            _populate_finger_landmarks(wrist_l, hand_l, sym_x)
        _populate_guides_from_template(
            guides,
            resolved_tpl,
            mesh_landmarks=mesh_landmarks,
            bbox_center=bbox_center,
            height_mm=H,
            detect_eyes=detect_eyes,
        )
        guides.metadata["source"] = "template" if template is not None else "mesh"
        guides.metadata["template"] = resolved_tpl.name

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

        # Fingers: built directly from unified `finger_<name>_<0..3>_<l|r>` pins in guides.pins
        if include_fingers:
            for fname in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                f_low = fname.lower()
                jpts = [guides.get_pin(f"finger_{f_low}_{k}_{s}") for k in range(4)]
                if any(p is None for p in jpts):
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
            for fname in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                f_low = fname.lower()
                for k in range(3):
                    bn = f"{fname}{k + 1}_{side}"
                    if bn in bones:
                        pin_to_bone[f"finger_{f_low}_{k}_{s}"] = bones[bn]
                if f"{fname}3_{side}" in bones:
                    pin_to_bone[f"finger_{f_low}_3_{s}"] = bones[f"{fname}3_{side}"]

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
