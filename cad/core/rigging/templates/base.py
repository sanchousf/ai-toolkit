"""
Core graph primitives and registry for Composable Auto-Rig Templates.

A ``RigTemplate`` is a directed hierarchy graph of ``RigTemplateNode`` entries where
each node declares:
  - its canonical guide pin name (e.g. ``pelvis``, ``shoulder_l``, ``leg1_coxa_l``)
  - a prioritized list of possible bone-name aliases used to match existing skeletons
  - optional ``landmark_profile`` referencing a part-level landmark detector by name
  - optional leaf ``tip_name`` (e.g. ``head_top``, ``hand_l``, ``toe_l``, ``jaw_tip``)
  - optional ``rel_offset`` (relative offset from parent in fractions of model height)
    so missing guides can be placed sensibly when ``fill_missing_guides=True``
  - optional bone-building hints (``bone_name``, ``bend_axis``, ``bend_direction``,
    ``leaf_length_frac``, ``hinge_group``, ``orient_digits``, ``bridge_bone_name``)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union


def _infer_side(name: str) -> Optional[str]:
    low = str(name).strip().lower()
    if low.endswith("_l"):
        return "l"
    if low.endswith("_r"):
        return "r"
    return None


def _swap_side_name(name: str, src_side: str = "l", dst_side: str = "r") -> str:
    low = str(name).strip().lower()
    s_suf = f"_{src_side.lower()}"
    d_suf = f"_{dst_side.lower()}"
    if low.endswith(s_suf):
        return low[: -len(s_suf)] + d_suf
    if low.endswith(d_suf):
        return low[: -len(d_suf)] + s_suf
    return low


def _norm_token(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace("_", "")
        .replace("-", "")
        .replace(".", "")
        .replace(" ", "")
    )


@dataclass
class RigTemplateNode:
    """Single node in a composable ``RigTemplate`` graph."""

    name: str
    aliases: Tuple[str, ...] = ()
    side: Optional[str] = None
    tip_name: Optional[str] = None
    rel_offset: Optional[Tuple[float, float, float]] = None
    exact_only_aliases: Tuple[str, ...] = ()
    landmark_profile: Optional[str] = None
    bone_name: Optional[str] = None
    bend_axis: Optional[Tuple[float, float, float]] = None
    bend_direction: Optional[Tuple[float, float, float]] = None
    leaf_length_frac: Optional[float] = None
    hinge_group: Optional[str] = None
    orient_digits: bool = False
    bridge_bone_name: Optional[str] = None
    center_on_sdf: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = str(self.name).strip().lower()
        if self.side is None:
            self.side = _infer_side(self.name)
        self.aliases = tuple(_norm_token(a) for a in self.aliases if str(a).strip())
        if not self.aliases:
            base = self.name
            if base.endswith("_l") or base.endswith("_r"):
                base = base[:-2]
            self.aliases = (_norm_token(base),)
        self.exact_only_aliases = tuple(_norm_token(a) for a in self.exact_only_aliases if str(a).strip())
        if self.tip_name is not None:
            self.tip_name = str(self.tip_name).strip().lower()
        if self.landmark_profile is not None:
            self.landmark_profile = str(self.landmark_profile).strip().lower() or None
        if self.rel_offset is not None:
            self.rel_offset = (
                float(self.rel_offset[0]),
                float(self.rel_offset[1]),
                float(self.rel_offset[2]),
            )
        if self.bend_axis is not None:
            self.bend_axis = (
                float(self.bend_axis[0]),
                float(self.bend_axis[1]),
                float(self.bend_axis[2]),
            )
        if self.bend_direction is not None:
            self.bend_direction = (
                float(self.bend_direction[0]),
                float(self.bend_direction[1]),
                float(self.bend_direction[2]),
            )
        if self.leaf_length_frac is not None:
            self.leaf_length_frac = float(self.leaf_length_frac)

    def clone(self) -> "RigTemplateNode":
        return RigTemplateNode(
            name=self.name,
            aliases=tuple(self.aliases),
            side=self.side,
            tip_name=self.tip_name,
            rel_offset=tuple(self.rel_offset) if self.rel_offset is not None else None,
            exact_only_aliases=tuple(self.exact_only_aliases),
            landmark_profile=self.landmark_profile,
            bone_name=self.bone_name,
            bend_axis=tuple(self.bend_axis) if self.bend_axis is not None else None,
            bend_direction=tuple(self.bend_direction) if self.bend_direction is not None else None,
            leaf_length_frac=self.leaf_length_frac,
            hinge_group=self.hinge_group,
            orient_digits=bool(self.orient_digits),
            bridge_bone_name=self.bridge_bone_name,
            center_on_sdf=bool(self.center_on_sdf),
            metadata=dict(self.metadata),
        )

    def to_build_spec(self) -> Dict[str, Any]:
        """Serialize only the bone-building hints needed by ``build_rig_from_guides``."""
        spec: Dict[str, Any] = {}
        if self.bone_name:
            spec["bone_name"] = self.bone_name
        if self.tip_name:
            spec["tip_name"] = self.tip_name
        if self.bend_axis is not None:
            spec["bend_axis"] = list(self.bend_axis)
        if self.bend_direction is not None:
            spec["bend_direction"] = list(self.bend_direction)
        if self.leaf_length_frac is not None:
            spec["leaf_length_frac"] = float(self.leaf_length_frac)
        if self.hinge_group:
            spec["hinge_group"] = self.hinge_group
        if self.orient_digits:
            spec["orient_digits"] = True
        if self.bridge_bone_name:
            spec["bridge_bone_name"] = self.bridge_bone_name
        if not self.center_on_sdf:
            spec["center_on_sdf"] = False
        return spec

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "aliases": list(self.aliases),
            "side": self.side,
            "tip_name": self.tip_name,
            "rel_offset": list(self.rel_offset) if self.rel_offset is not None else None,
            "exact_only_aliases": list(self.exact_only_aliases),
            "landmark_profile": self.landmark_profile,
            "bone_name": self.bone_name,
            "bend_axis": list(self.bend_axis) if self.bend_axis is not None else None,
            "bend_direction": list(self.bend_direction) if self.bend_direction is not None else None,
            "leaf_length_frac": self.leaf_length_frac,
            "hinge_group": self.hinge_group,
            "orient_digits": bool(self.orient_digits),
            "bridge_bone_name": self.bridge_bone_name,
            "center_on_sdf": bool(self.center_on_sdf),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RigTemplateNode":
        rel = data.get("rel_offset")
        bax = data.get("bend_axis")
        bdir = data.get("bend_direction")
        return cls(
            name=str(data["name"]),
            aliases=tuple(data.get("aliases") or ()),
            side=data.get("side"),
            tip_name=data.get("tip_name"),
            rel_offset=(float(rel[0]), float(rel[1]), float(rel[2])) if rel is not None else None,
            exact_only_aliases=tuple(data.get("exact_only_aliases") or ()),
            landmark_profile=data.get("landmark_profile"),
            bone_name=data.get("bone_name"),
            bend_axis=(float(bax[0]), float(bax[1]), float(bax[2])) if bax is not None else None,
            bend_direction=(float(bdir[0]), float(bdir[1]), float(bdir[2])) if bdir is not None else None,
            leaf_length_frac=data.get("leaf_length_frac"),
            hinge_group=data.get("hinge_group"),
            orient_digits=bool(data.get("orient_digits", False)),
            bridge_bone_name=data.get("bridge_bone_name"),
            center_on_sdf=bool(data.get("center_on_sdf", True)),
            metadata=dict(data.get("metadata") or {}),
        )


class RigTemplate:
    """
    Composable directed hierarchy graph of ``RigTemplateNode`` entries.

    Supports both fluent chaining (``t.mod(...).attach(...).remove(...)``) and
    Pythonic indexing (``t["neck"] = templates["humanoid"]["chest"]``).
    """

    def __init__(
        self,
        name: str = "custom",
        *,
        root: Optional[str] = None,
        nodes: Optional[Dict[str, RigTemplateNode]] = None,
        edges: Optional[Sequence[Tuple[str, str]]] = None,
        symmetry_axis: int = 0,
        landmark_profile: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.name: str = str(name)
        self.nodes: Dict[str, RigTemplateNode] = {}
        if nodes:
            for _, v in nodes.items():
                node = v.clone()
                self.nodes[node.name] = node
        self.edges: List[Tuple[str, str]] = []
        if edges:
            seen: Set[Tuple[str, str]] = set()
            for a, b in edges:
                a_k, b_k = str(a).strip().lower(), str(b).strip().lower()
                if a_k in self.nodes and b_k in self.nodes and a_k != b_k and (a_k, b_k) not in seen:
                    self.edges.append((a_k, b_k))
                    seen.add((a_k, b_k))
        self.root: Optional[str] = str(root).strip().lower() if root else (next(iter(self.nodes), None))
        self.symmetry_axis: int = int(symmetry_axis)
        self.landmark_profile: Optional[str] = (
            str(landmark_profile).strip().lower() if landmark_profile else None
        )
        self.metadata: Dict[str, Any] = dict(metadata or {})

    # ------------------------------------------------------------------
    # Graph queries
    # ------------------------------------------------------------------

    def __contains__(self, node_name: str) -> bool:
        return self._resolve_node_key(node_name) is not None

    def __len__(self) -> int:
        return len(self.nodes)

    def _resolve_node_key(self, name: str) -> Optional[str]:
        """Resolve an exact node name OR an ``alias[_l|_r]`` / ``tip_name`` reference."""
        raw = str(name).strip().lower()
        if raw in self.nodes:
            return raw

        side = _infer_side(raw)
        base_raw = raw[:-2] if side is not None else raw
        tok = _norm_token(base_raw)

        for key, node in self.nodes.items():
            if node.side != side:
                continue
            if tok in node.aliases:
                return key

        if side is None:
            matches = [key for key, node in self.nodes.items() if tok in node.aliases]
            if len(matches) == 1:
                return matches[0]

        for key, node in self.nodes.items():
            if node.tip_name == raw:
                return key

        return None

    def parents_of(self, node_name: str) -> List[str]:
        key = self._resolve_node_key(node_name)
        if key is None:
            return []
        return [a for a, b in self.edges if b == key]

    def children_of(self, node_name: str) -> List[str]:
        key = self._resolve_node_key(node_name)
        if key is None:
            return []
        return [b for a, b in self.edges if a == key]

    def ancestors_of(self, node_name: str) -> Set[str]:
        key = self._resolve_node_key(node_name)
        if key is None:
            return set()
        anc: Set[str] = set()
        q = deque(self.parents_of(key))
        while q:
            cur = q.popleft()
            if cur in anc:
                continue
            anc.add(cur)
            for p in self.parents_of(cur):
                if p not in anc:
                    q.append(p)
        return anc

    def descendants_of(self, node_name: str, *, include_self: bool = False) -> List[str]:
        key = self._resolve_node_key(node_name)
        if key is None:
            return []
        order: List[str] = []
        visited: Set[str] = set()
        q = deque([key])
        while q:
            cur = q.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            if include_self or cur != key:
                order.append(cur)
            for ch in self.children_of(cur):
                if ch not in visited:
                    q.append(ch)
        return order

    def roots(self) -> List[str]:
        has_parent = {b for _, b in self.edges}
        r = [k for k in self.nodes if k not in has_parent]
        if self.root and self.root in r:
            r.remove(self.root)
            r.insert(0, self.root)
        return r

    def topological_order(self) -> List[str]:
        """Return nodes in parent-before-child BFS order starting from roots."""
        order: List[str] = []
        visited: Set[str] = set()
        q = deque(self.roots())
        while q:
            cur = q.popleft()
            if cur in visited or cur not in self.nodes:
                continue
            visited.add(cur)
            order.append(cur)
            for ch in self.children_of(cur):
                if ch not in visited:
                    q.append(ch)
        for k in self.nodes:
            if k not in visited:
                order.append(k)
        return order

    # ------------------------------------------------------------------
    # Construction & composition API
    # ------------------------------------------------------------------

    def set_landmark_profile(self, profile: Optional[str]) -> "RigTemplate":
        """Assign ``profile`` to this template AND every node currently in it. Returns ``self``."""
        val = str(profile).strip().lower() if profile else None
        self.landmark_profile = val
        for nd in self.nodes.values():
            nd.landmark_profile = val
        return self

    def landmark_profiles(self) -> List[str]:
        """Return ordered unique landmark profiles referenced across this template's nodes (topological order)."""
        seen: List[str] = []
        for nkey in self.topological_order():
            prof = self.nodes[nkey].landmark_profile or self.landmark_profile
            if prof and prof not in seen:
                seen.append(prof)
        return seen

    def clone(self) -> "RigTemplate":
        return RigTemplate(
            name=self.name,
            root=self.root,
            nodes={k: v.clone() for k, v in self.nodes.items()},
            edges=list(self.edges),
            symmetry_axis=self.symmetry_axis,
            landmark_profile=self.landmark_profile,
            metadata=dict(self.metadata),
        )

    def add_node(
        self,
        node: RigTemplateNode,
        parent: Optional[str] = None,
    ) -> "RigTemplate":
        n = node.clone()
        self.nodes[n.name] = n
        if self.root is None:
            self.root = n.name
        if parent is not None:
            pkey = self._resolve_node_key(parent)
            if pkey is None:
                raise KeyError(f"Parent node '{parent}' not found in template '{self.name}'.")
            if (pkey, n.name) not in self.edges:
                self.edges.append((pkey, n.name))
        return self

    def get(self, node_name: str) -> "RigTemplate":
        """Extract a cloned sub-template rooted at ``node_name``."""
        key = self._resolve_node_key(node_name)
        if key is None:
            raise KeyError(f"Node '{node_name}' not found in template '{self.name}'.")
        sub_keys = set(self.descendants_of(key, include_self=True))
        sub_nodes = {k: self.nodes[k].clone() for k in self.nodes if k in sub_keys}
        sub_edges = [(a, b) for a, b in self.edges if a in sub_keys and b in sub_keys]
        return RigTemplate(
            name=f"{self.name}.{key}",
            root=key,
            nodes=sub_nodes,
            edges=sub_edges,
            symmetry_axis=self.symmetry_axis,
            landmark_profile=self.landmark_profile,
            metadata=dict(self.metadata),
        )

    def __getitem__(self, node_name: str) -> "RigTemplate":
        return self.get(node_name)

    def __setitem__(self, node_name: str, replacement: Union["RigTemplate", str]) -> None:
        self.mod(node_name, replacement)

    def with_side(self, side: str, *, mirror_axis: Optional[int] = None) -> "RigTemplate":
        """
        Return a clone where unsided nodes receive a ``_{side}`` suffix (``l`` or ``r``).
        If ``side == 'r'`` and ``mirror_axis`` is set (default ``self.symmetry_axis``),
        flips the sign of ``rel_offset[mirror_axis]``.
        """
        s = str(side).strip().lower()
        if s not in ("l", "r"):
            raise ValueError(f"side must be 'l' or 'r', got {side!r}")
        ax = self.symmetry_axis if mirror_axis is None else int(mirror_axis)
        rename: Dict[str, str] = {}
        new_nodes: Dict[str, RigTemplateNode] = {}
        for k, node in self.nodes.items():
            nn = node.clone()
            if nn.side is None:
                new_key = f"{k}_{s}"
                nn.name = new_key
                nn.side = s
                if nn.tip_name is not None and _infer_side(nn.tip_name) is None:
                    nn.tip_name = f"{nn.tip_name}_{s}"
                if nn.bone_name is not None and not nn.bone_name.endswith(("_L", "_R")):
                    nn.bone_name = f"{nn.bone_name}_{s.upper()}"
                if nn.bridge_bone_name is not None and not nn.bridge_bone_name.endswith(("_L", "_R")):
                    nn.bridge_bone_name = f"{nn.bridge_bone_name}_{s.upper()}"
                if nn.hinge_group is not None and _infer_side(nn.hinge_group) is None:
                    nn.hinge_group = f"{nn.hinge_group}_{s}"
            else:
                new_key = k
            if s == "r":
                if nn.rel_offset is not None:
                    ro = list(nn.rel_offset)
                    ro[ax] = -ro[ax]
                    nn.rel_offset = (ro[0], ro[1], ro[2])
                if nn.bend_direction is not None:
                    bd = list(nn.bend_direction)
                    bd[ax] = -bd[ax]
                    nn.bend_direction = (bd[0], bd[1], bd[2])
            rename[k] = new_key
            new_nodes[new_key] = nn
        new_edges = [(rename[a], rename[b]) for a, b in self.edges]
        new_root = rename.get(self.root, self.root) if self.root else None
        return RigTemplate(
            name=f"{self.name}_{s}",
            root=new_root,
            nodes=new_nodes,
            edges=new_edges,
            symmetry_axis=self.symmetry_axis,
            landmark_profile=self.landmark_profile,
            metadata=dict(self.metadata),
        )

    def with_prefix(self, prefix: str = "", suffix: str = "") -> "RigTemplate":
        """Return a clone with every node name (and tip_name) prefixed/suffixed, preserving ``_l``/``_r``."""
        if not prefix and not suffix:
            return self.clone()
        rename: Dict[str, str] = {}
        new_nodes: Dict[str, RigTemplateNode] = {}

        def _apply(n: str) -> str:
            sd = _infer_side(n)
            base = n[:-2] if sd else n
            out = f"{prefix}{base}{suffix}"
            return f"{out}_{sd}" if sd else out

        for k, node in self.nodes.items():
            nn = node.clone()
            nk = _apply(k)
            nn.name = nk
            if nn.tip_name is not None:
                nn.tip_name = _apply(nn.tip_name)
            if nn.bone_name is not None:
                p_cap = "".join(p.capitalize() for p in prefix.split("_") if p)
                s_cap = "".join(p.capitalize() for p in suffix.split("_") if p)
                b_sd = nn.bone_name[-2:] if nn.bone_name.endswith(("_L", "_R")) else ""
                b_base = nn.bone_name[:-2] if b_sd else nn.bone_name
                nn.bone_name = f"{p_cap + '_' if p_cap else ''}{b_base}{'_' + s_cap if s_cap else ''}{b_sd}"
            if nn.bridge_bone_name is not None:
                p_cap = "".join(p.capitalize() for p in prefix.split("_") if p)
                b_sd = nn.bridge_bone_name[-2:] if nn.bridge_bone_name.endswith(("_L", "_R")) else ""
                b_base = nn.bridge_bone_name[:-2] if b_sd else nn.bridge_bone_name
                nn.bridge_bone_name = f"{p_cap + '_' if p_cap else ''}{b_base}{b_sd}"
            if nn.hinge_group is not None:
                nn.hinge_group = _apply(nn.hinge_group)
            base_nk = nk[:-2] if nn.side else nk
            tok_nk = _norm_token(base_nk)
            if tok_nk not in nn.aliases:
                nn.aliases = (tok_nk,) + nn.aliases
            rename[k] = nk
            new_nodes[nk] = nn
        new_edges = [(rename[a], rename[b]) for a, b in self.edges]
        new_root = rename.get(self.root, self.root) if self.root else None
        return RigTemplate(
            name=f"{prefix}{self.name}{suffix}",
            root=new_root,
            nodes=new_nodes,
            edges=new_edges,
            symmetry_axis=self.symmetry_axis,
            landmark_profile=self.landmark_profile,
            metadata=dict(self.metadata),
        )

    def mirror(
        self,
        src_side: str = "l",
        dst_side: str = "r",
        *,
        axis: Optional[int] = None,
    ) -> "RigTemplate":
        """Return a mirrored clone swapping ``_l`` <-> ``_r`` and flipping ``rel_offset[axis]``."""
        ax = self.symmetry_axis if axis is None else int(axis)
        rename: Dict[str, str] = {}
        new_nodes: Dict[str, RigTemplateNode] = {}
        for k, node in self.nodes.items():
            nn = node.clone()
            nk = _swap_side_name(k, src_side, dst_side)
            nn.name = nk
            if nn.side == src_side:
                nn.side = dst_side
            elif nn.side == dst_side:
                nn.side = src_side
            if nn.tip_name is not None:
                nn.tip_name = _swap_side_name(nn.tip_name, src_side, dst_side)
            if nn.bone_name is not None:
                s_u, d_u = f"_{src_side.upper()}", f"_{dst_side.upper()}"
                if nn.bone_name.endswith(s_u):
                    nn.bone_name = nn.bone_name[:-2] + d_u
                elif nn.bone_name.endswith(d_u):
                    nn.bone_name = nn.bone_name[:-2] + s_u
            if nn.bridge_bone_name is not None:
                s_u, d_u = f"_{src_side.upper()}", f"_{dst_side.upper()}"
                if nn.bridge_bone_name.endswith(s_u):
                    nn.bridge_bone_name = nn.bridge_bone_name[:-2] + d_u
                elif nn.bridge_bone_name.endswith(d_u):
                    nn.bridge_bone_name = nn.bridge_bone_name[:-2] + s_u
            if nn.hinge_group is not None:
                nn.hinge_group = _swap_side_name(nn.hinge_group, src_side, dst_side)
            if nn.rel_offset is not None:
                ro = list(nn.rel_offset)
                ro[ax] = -ro[ax]
                nn.rel_offset = (ro[0], ro[1], ro[2])
            if nn.bend_direction is not None:
                bd = list(nn.bend_direction)
                bd[ax] = -bd[ax]
                nn.bend_direction = (bd[0], bd[1], bd[2])
            rename[k] = nk
            new_nodes[nk] = nn
        new_edges = [(rename[a], rename[b]) for a, b in self.edges]
        new_root = rename.get(self.root, self.root) if self.root else None
        return RigTemplate(
            name=f"{self.name}_mirrored",
            root=new_root,
            nodes=new_nodes,
            edges=new_edges,
            symmetry_axis=self.symmetry_axis,
            landmark_profile=self.landmark_profile,
            metadata=dict(self.metadata),
        )

    def _coerce_template(self, obj: Union["RigTemplate", str]) -> "RigTemplate":
        if isinstance(obj, RigTemplate):
            return obj.clone()
        if isinstance(obj, str):
            return RIG_TEMPLATES[obj]
        raise TypeError(f"Expected RigTemplate or template name str, got {type(obj).__name__}")

    def attach(
        self,
        parent_name: str,
        branch: Union["RigTemplate", str],
        *,
        prefix: str = "",
        suffix: str = "",
    ) -> "RigTemplate":
        """Attach ``branch`` as a child subtree under ``parent_name`` (deduplicating colliding node names)."""
        pkey = self._resolve_node_key(parent_name)
        if pkey is None:
            raise KeyError(f"Parent node '{parent_name}' not found in template '{self.name}'.")
        sub = self._coerce_template(branch)
        if prefix or suffix:
            sub = sub.with_prefix(prefix=prefix, suffix=suffix)

        rename: Dict[str, str] = {}
        for k, node in sub.nodes.items():
            target_k = k
            if target_k in self.nodes:
                sd = _infer_side(target_k)
                base = target_k[:-2] if sd else target_k
                idx = 2
                while True:
                    cand = f"{base}_{idx}_{sd}" if sd else f"{base}_{idx}"
                    if cand not in self.nodes and cand not in rename.values():
                        target_k = cand
                        break
                    idx += 1
            nn = node.clone()
            nn.name = target_k
            if nn.landmark_profile is None and sub.landmark_profile is not None:
                nn.landmark_profile = sub.landmark_profile
            if nn.tip_name is not None and nn.tip_name in self.nodes:
                sd = _infer_side(nn.tip_name)
                base = nn.tip_name[:-2] if sd else nn.tip_name
                nn.tip_name = f"{base}_2_{sd}" if sd else f"{base}_2"
            rename[k] = target_k
            self.nodes[target_k] = nn

        for a, b in sub.edges:
            edge = (rename[a], rename[b])
            if edge not in self.edges:
                self.edges.append(edge)

        sub_roots = sub.roots()
        for r in sub_roots:
            edge = (pkey, rename[r])
            if edge not in self.edges:
                self.edges.append(edge)
        return self

    def remove(self, node_name: str, *, stitch: bool = False) -> "RigTemplate":
        """
        Remove ``node_name`` (and by default its entire descendant subtree).

        If ``stitch=True``, removes only ``node_name`` and reconnects its parent(s)
        directly to its children.
        """
        key = self._resolve_node_key(node_name)
        if key is None:
            raise KeyError(f"Node '{node_name}' not found in template '{self.name}'.")
        if stitch:
            parents = self.parents_of(key)
            children = self.children_of(key)
            self.nodes.pop(key, None)
            self.edges = [(a, b) for a, b in self.edges if a != key and b != key]
            for p in parents:
                for ch in children:
                    if p != ch and (p, ch) not in self.edges:
                        self.edges.append((p, ch))
            if self.root == key:
                self.root = children[0] if children else (next(iter(self.nodes), None))
            return self

        to_drop = set(self.descendants_of(key, include_self=True))
        for k in to_drop:
            self.nodes.pop(k, None)
        self.edges = [(a, b) for a, b in self.edges if a not in to_drop and b not in to_drop]
        if self.root in to_drop:
            self.root = next(iter(self.nodes), None)
        return self

    def mod(
        self,
        node_name: str,
        replacement: Union["RigTemplate", str],
        *,
        prefix: str = "",
        suffix: str = "",
    ) -> "RigTemplate":
        """
        Replace the subtree rooted at ``node_name`` with ``replacement``, re-attaching
        ``node_name``'s parent(s) to ``replacement``'s root. Returns ``self`` for chaining.
        """
        key = self._resolve_node_key(node_name)
        if key is None:
            raise KeyError(f"Node '{node_name}' not found in template '{self.name}'.")
        parents = self.parents_of(key)
        was_root = (self.root == key)
        self.remove(key, stitch=False)

        sub = self._coerce_template(replacement)
        if prefix or suffix:
            sub = sub.with_prefix(prefix=prefix, suffix=suffix)

        if not parents:
            rename: Dict[str, str] = {}
            for k, node in sub.nodes.items():
                target_k = k
                if target_k in self.nodes:
                    sd = _infer_side(target_k)
                    base = target_k[:-2] if sd else target_k
                    idx = 2
                    while True:
                        cand = f"{base}_{idx}_{sd}" if sd else f"{base}_{idx}"
                        if cand not in self.nodes and cand not in rename.values():
                            target_k = cand
                            break
                        idx += 1
                nn = node.clone()
                nn.name = target_k
                if nn.landmark_profile is None and sub.landmark_profile is not None:
                    nn.landmark_profile = sub.landmark_profile
                rename[k] = target_k
                self.nodes[target_k] = nn
            for a, b in sub.edges:
                edge = (rename[a], rename[b])
                if edge not in self.edges:
                    self.edges.append(edge)
            if was_root and sub.root in rename:
                self.root = rename[sub.root]
            return self

        self.attach(parents[0], sub)
        if len(parents) > 1 and sub.root is not None:
            for extra_p in parents[1:]:
                if (extra_p, sub.root) not in self.edges and sub.root in self.nodes:
                    self.edges.append((extra_p, sub.root))
        return self

    replace = mod

    def export_build_specs(self) -> Dict[str, Dict[str, Any]]:
        """Export per-pin bone-building hints for ``build_rig_from_guides``."""
        out: Dict[str, Dict[str, Any]] = {}
        for k, nd in self.nodes.items():
            sp = nd.to_build_spec()
            if sp:
                out[k] = sp
        return out

    # ------------------------------------------------------------------
    # Serialization (for sandbox IPC & CollabBridge)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "root": self.root,
            "symmetry_axis": int(self.symmetry_axis),
            "landmark_profile": self.landmark_profile,
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "edges": [[a, b] for a, b in self.edges],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RigTemplate":
        raw_nodes = data.get("nodes") or {}
        nodes = {
            str(k).strip().lower(): RigTemplateNode.from_dict(v)
            for k, v in raw_nodes.items()
        }
        edges = [(str(a).strip().lower(), str(b).strip().lower()) for a, b in (data.get("edges") or [])]
        return cls(
            name=str(data.get("name", "custom")),
            root=data.get("root"),
            nodes=nodes,
            edges=edges,
            symmetry_axis=int(data.get("symmetry_axis", 0)),
            landmark_profile=data.get("landmark_profile"),
            metadata=dict(data.get("metadata") or {}),
        )


def build_chain(
    name: str,
    specs: Sequence[RigTemplateNode],
    *,
    landmark_profile: Optional[str] = None,
) -> RigTemplate:
    """Build a linear chain ``RigTemplate`` from an ordered sequence of nodes."""
    tpl = RigTemplate(name=name)
    prev: Optional[str] = None
    for nd in specs:
        tpl.add_node(nd, parent=prev)
        prev = nd.name
    if landmark_profile:
        tpl.set_landmark_profile(landmark_profile)
    return tpl


class TemplateRegistry:
    """
    Auto-populated catalog of built-in body-part and full-creature ``RigTemplate`` graphs.

    Indexing ``templates["horse"]`` always returns a fresh ``.clone()`` so callers
    can freely mutate and compose templates without affecting the global catalog.
    """

    def __init__(self) -> None:
        self._builders: Dict[str, Any] = {}
        self._aliases: Dict[str, str] = {}
        self._creatures: List[str] = []

    def register(
        self,
        name: str,
        builder: Any,
        *,
        aliases: Sequence[str] = (),
        is_creature: bool = False,
    ) -> None:
        key = str(name).strip().lower()
        self._builders[key] = builder
        if is_creature and key not in self._creatures:
            self._creatures.append(key)
        for al in aliases:
            self._aliases[str(al).strip().lower()] = key

    def list_names(self, *, include_parts: bool = True) -> List[str]:
        if not include_parts:
            return [c for c in self._creatures if c in self._builders]
        return sorted(self._builders.keys())

    def __contains__(self, name: str) -> bool:
        key = str(name).strip().lower()
        return key in self._builders or key in self._aliases

    def __getitem__(self, name: str) -> RigTemplate:
        key = str(name).strip().lower()
        key = self._aliases.get(key, key)
        if key not in self._builders:
            avail = ", ".join(self.list_names(include_parts=False))
            raise KeyError(f"Unknown rig template '{name}'. Built-in creatures: {avail}")
        res = self._builders[key]
        return res.clone() if isinstance(res, RigTemplate) else res()

    def get(self, name: str, default: Optional[RigTemplate] = None) -> Optional[RigTemplate]:
        try:
            return self[name]
        except KeyError:
            return default


RIG_TEMPLATES = TemplateRegistry()
templates = RIG_TEMPLATES


def register_template(
    name: str,
    builder: Any,
    *,
    aliases: Sequence[str] = (),
    is_creature: bool = False,
) -> None:
    """Register a body-part or full-creature template builder into ``RIG_TEMPLATES``."""
    RIG_TEMPLATES.register(name, builder, aliases=aliases, is_creature=is_creature)


def resolve_template(
    template: Optional[Union[RigTemplate, str, Dict[str, Any]]],
    *,
    default: str = "humanoid",
) -> RigTemplate:
    """Resolve ``None``, a template name string, a serialized dict, or a ``RigTemplate`` instance."""
    if template is None:
        return RIG_TEMPLATES[default]
    if isinstance(template, RigTemplate):
        return template.clone()
    if isinstance(template, str):
        return RIG_TEMPLATES[template]
    if isinstance(template, dict):
        return RigTemplate.from_dict(template)
    raise TypeError(f"Unsupported rig template type: {type(template).__name__}")
