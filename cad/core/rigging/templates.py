"""
Composable Rig Template Graph & Library for Graph-Matched Auto-Rigging.

A ``RigTemplate`` is a directed hierarchy graph of ``RigTemplateNode`` entries where
each node declares:
  - its canonical guide pin name (e.g. ``pelvis``, ``shoulder_l``, ``leg1_coxa_l``)
  - a prioritized list of possible bone-name aliases used to match existing skeletons
  - optional leaf ``tip_name`` (e.g. ``head_top``, ``hand_l``, ``toe_l``, ``jaw_tip``)
  - optional ``rel_offset`` (relative offset from parent in fractions of model height)
    so missing guides can be placed sensibly when ``fill_missing_guides=True``

Templates are composable from reusable body-part templates (arms, legs, spines, heads,
wings, tails, scorpion tails, spider legs, pincers, 5-finger hands) into full creatures
and arbitrary custom hybrids using either fluent or Pythonic indexing syntax:

    # Fluent API
    t = (
        templates["horse"]
        .mod("neck", templates["humanoid"].get("chest"))
        .mod("tail", templates["scorpion"].get("tail"))
        .remove("forearm_l")
    )

    # Imperative Python API (also supported inside sandboxed bridge evaluation)
    template = templates["horse"]
    template["neck"] = templates["humanoid"]["chest"]
    template["tail"] = templates["scorpion"]["tail"]
    template.remove("forearm_l")
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union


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
        if self.rel_offset is not None:
            self.rel_offset = (
                float(self.rel_offset[0]),
                float(self.rel_offset[1]),
                float(self.rel_offset[2]),
            )

    def clone(self) -> "RigTemplateNode":
        return RigTemplateNode(
            name=self.name,
            aliases=tuple(self.aliases),
            side=self.side,
            tip_name=self.tip_name,
            rel_offset=tuple(self.rel_offset) if self.rel_offset is not None else None,
            exact_only_aliases=tuple(self.exact_only_aliases),
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "aliases": list(self.aliases),
            "side": self.side,
            "tip_name": self.tip_name,
            "rel_offset": list(self.rel_offset) if self.rel_offset is not None else None,
            "exact_only_aliases": list(self.exact_only_aliases),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RigTemplateNode":
        rel = data.get("rel_offset")
        return cls(
            name=str(data["name"]),
            aliases=tuple(data.get("aliases") or ()),
            side=data.get("side"),
            tip_name=data.get("tip_name"),
            rel_offset=(float(rel[0]), float(rel[1]), float(rel[2])) if rel is not None else None,
            exact_only_aliases=tuple(data.get("exact_only_aliases") or ()),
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
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.name: str = str(name)
        self.nodes: Dict[str, RigTemplateNode] = {}
        if nodes:
            for k, v in nodes.items():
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

        # Check tip_name match (e.g. "head_top" -> "chin" only if exact node not present? No, match alias+side first)
        side = _infer_side(raw)
        base_raw = raw[:-2] if side is not None else raw
        tok = _norm_token(base_raw)

        # 1. Exact alias + side match (e.g. "forearm_l" -> "elbow_l" whose aliases include "forearm")
        for key, node in self.nodes.items():
            if node.side != side:
                continue
            if tok in node.aliases:
                return key

        # 2. Exact alias match ignoring side if caller gave an unsided name and only one node matches
        if side is None:
            matches = [key for key, node in self.nodes.items() if tok in node.aliases]
            if len(matches) == 1:
                return matches[0]

        # 3. Tip name match (e.g. "hand_l" -> "wrist_l" or "toe_l" -> "ankle_l")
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

    def clone(self) -> "RigTemplate":
        return RigTemplate(
            name=self.name,
            root=self.root,
            nodes={k: v.clone() for k, v in self.nodes.items()},
            edges=list(self.edges),
            symmetry_axis=self.symmetry_axis,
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
            else:
                new_key = k
            if s == "r" and nn.rel_offset is not None:
                ro = list(nn.rel_offset)
                ro[ax] = -ro[ax]
                nn.rel_offset = (ro[0], ro[1], ro[2])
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
            # Also add the prefixed base as highest-priority alias so bones matching the prefixed name win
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
            if nn.rel_offset is not None:
                ro = list(nn.rel_offset)
                ro[ax] = -ro[ax]
                nn.rel_offset = (ro[0], ro[1], ro[2])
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
            # Replacing the root itself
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
                rename[k] = target_k
                self.nodes[target_k] = nn
            for a, b in sub.edges:
                edge = (rename[a], rename[b])
                if edge not in self.edges:
                    self.edges.append(edge)
            if was_root and sub.root in rename:
                self.root = rename[sub.root]
            return self

        # Attach under the first parent and also link any additional parents
        self.attach(parents[0], sub)
        if len(parents) > 1 and sub.root is not None:
            for extra_p in parents[1:]:
                if (extra_p, sub.root) not in self.edges and sub.root in self.nodes:
                    self.edges.append((extra_p, sub.root))
        return self

    replace = mod

    # ------------------------------------------------------------------
    # Serialization (for sandbox IPC & CollabBridge)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "root": self.root,
            "symmetry_axis": int(self.symmetry_axis),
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
            metadata=dict(data.get("metadata") or {}),
        )


# ==============================================================================
# Modular Body-Part Templates
# ==============================================================================


def _build_chain(
    name: str,
    specs: Sequence[RigTemplateNode],
) -> RigTemplate:
    tpl = RigTemplate(name=name)
    prev: Optional[str] = None
    for nd in specs:
        tpl.add_node(nd, parent=prev)
        prev = nd.name
    return tpl


def _part_spine_biped() -> RigTemplate:
    return _build_chain(
        "spine_biped",
        [
            RigTemplateNode("pelvis", ("pelvis", "hips", "hip", "root"), exact_only_aliases=("hip", "hips", "root")),
            RigTemplateNode("spine", ("spinelower", "spine1", "spine"), rel_offset=(0.0, 0.0, 0.09)),
            RigTemplateNode("chest", ("chest", "spine2", "spineupper", "upperchest", "thorax"), rel_offset=(0.0, 0.0, 0.14), exact_only_aliases=("thorax",)),
            RigTemplateNode("neck", ("neck", "neck1"), rel_offset=(0.0, 0.0, 0.09)),
        ],
    )


def _part_head_humanoid() -> RigTemplate:
    tpl = RigTemplate(name="head_humanoid")
    tpl.add_node(RigTemplateNode("chin", ("head",), tip_name="head_top", rel_offset=(0.0, 0.0, 0.05)))
    tpl.add_node(RigTemplateNode("jaw", ("jaw", "mandible", "chin"), tip_name="jaw_tip", rel_offset=(0.0, -0.05, 0.01)), parent="chin")
    tpl.add_node(RigTemplateNode("mouth_l", ("mouth", "lip", "mouthcorner"), side="l", rel_offset=(0.025, -0.04, 0.005)), parent="jaw")
    tpl.add_node(RigTemplateNode("mouth_r", ("mouth", "lip", "mouthcorner"), side="r", rel_offset=(-0.025, -0.04, 0.005)), parent="jaw")
    tpl.add_node(RigTemplateNode("eye_l", ("eye", "eyeball"), side="l", rel_offset=(0.028, -0.06, 0.065)), parent="chin")
    tpl.add_node(RigTemplateNode("eye_r", ("eye", "eyeball"), side="r", rel_offset=(-0.028, -0.06, 0.065)), parent="chin")
    return tpl


def _part_head_animal() -> RigTemplate:
    tpl = RigTemplate(name="head_animal")
    tpl.add_node(RigTemplateNode("chin", ("head",), tip_name="head_top", rel_offset=(0.0, -0.14, 0.06)))
    tpl.add_node(RigTemplateNode("ear_l", ("ear",), side="l", tip_name="ear_tip_l", rel_offset=(0.05, 0.02, 0.08)), parent="chin")
    tpl.add_node(RigTemplateNode("ear_r", ("ear",), side="r", tip_name="ear_tip_r", rel_offset=(-0.05, 0.02, 0.08)), parent="chin")
    return tpl


def _part_arm(side: str = "l", *, with_clavicle: bool = True) -> RigTemplate:
    nodes: List[RigTemplateNode] = []
    if with_clavicle:
        nodes.append(
            RigTemplateNode(
                "clavicle",
                ("clavicle", "collar", "shoulder"),
                rel_offset=(0.05, 0.0, 0.03),
                exact_only_aliases=("shoulder",),
                metadata={"optional_in_fill": True},
            )
        )
    nodes.extend([
        RigTemplateNode("shoulder", ("upperarm", "arm", "humerus"), rel_offset=(0.11, 0.0, 0.02), exact_only_aliases=("arm",)),
        RigTemplateNode("elbow", ("forearm", "lowerarm", "elbow"), rel_offset=(0.14, 0.01, -0.06)),
        RigTemplateNode("wrist", ("hand", "wrist"), tip_name="hand", rel_offset=(0.14, -0.01, -0.06), exact_only_aliases=("hand",)),
        RigTemplateNode("hand", ("palm", "handpalm", "metacarpal"), rel_offset=(0.025, -0.01, -0.015), exact_only_aliases=("palm",), metadata={"is_hand_palm": True}),
    ])
    return _build_chain("arm", nodes).with_side(side)


def _part_hand_fingers(side: str = "l") -> RigTemplate:
    """5-finger hand template (Thumb, Index, Middle, Ring, Pinky; 3 phalanges + tip each) attachable under ``hand_<side>``."""
    tpl = RigTemplate(name=f"hand_fingers_{side}")
    x_sign = 1.0 if side == "l" else -1.0
    finger_specs = [
        ("thumb", ("thumb",), (-0.008, -0.025, -0.015)),
        ("index", ("index",), (0.024, -0.014, -0.012)),
        ("middle", ("middle",), (0.028, 0.0, -0.012)),
        ("ring", ("ring",), (0.024, 0.014, -0.012)),
        ("pinky", ("pinky", "little"), (0.020, 0.026, -0.012)),
    ]
    phalanx_tags = (
        ("1", "proximal", "prox", "meta"),
        ("2", "intermediate", "inter", "mid"),
        ("3", "distal", "tip"),
    )
    for fname, aliases, base_off in finger_specs:
        prev: Optional[str] = None
        for idx, tags in enumerate(phalanx_tags):
            pname = f"finger_{fname}_{idx}_{side}"
            toks: List[str] = []
            for al in aliases:
                for tag in tags:
                    toks.append(f"{al}{tag}")
                    toks.append(f"hand{al}{tag}")
            nd = RigTemplateNode(
                pname,
                tuple(toks),
                side=side,
                tip_name=f"finger_{fname}_3_{side}" if idx == 2 else None,
                rel_offset=(x_sign * base_off[0] * 0.4, base_off[1] * 0.4, base_off[2] * 0.4),
                metadata={"finger_name": fname.capitalize(), "finger_index": idx, "is_finger": True},
            )
            tpl.add_node(nd, parent=prev)
            prev = nd.name
    return tpl


def _part_foot_toes(side: str = "l") -> RigTemplate:
    """5-toe foot template (BigToe..PinkyToe, 2 segments each) attachable under ``toe_<side>``."""
    tpl = RigTemplate(name=f"foot_toes_{side}")
    x_sign = 1.0 if side == "l" else -1.0
    toe_specs = [
        ("bigtoe", ("bigtoe", "toe1", "hallux"), -0.016),
        ("indextoe", ("indextoe", "toe2"), -0.008),
        ("middletoe", ("middletoe", "toe3"), 0.0),
        ("ringtoe", ("ringtoe", "toe4"), 0.008),
        ("pinkytoe", ("pinkytoe", "toe5", "littletoe"), 0.016),
    ]
    for tname, aliases, lat_off in toe_specs:
        base_nd = RigTemplateNode(
            f"{tname}_{side}",
            aliases,
            side=side,
            tip_name=f"{tname}_tip_{side}",
            rel_offset=(x_sign * lat_off, -0.025, -0.003),
            metadata={"toe_name": tname, "is_toe_digit": True},
        )
        tpl.add_node(base_nd)
    return tpl


def _part_leg_biped(side: str = "l") -> RigTemplate:
    return _build_chain(
        "leg_biped",
        [
            RigTemplateNode("hip", ("thigh", "upleg", "upperleg", "hip"), rel_offset=(0.07, 0.0, -0.03), exact_only_aliases=("hip",)),
            RigTemplateNode("knee", ("shin", "lowerleg", "calf", "leg", "knee"), rel_offset=(0.01, -0.01, -0.22), exact_only_aliases=("leg",)),
            RigTemplateNode("ankle", ("foot", "ankle"), tip_name="toe", rel_offset=(0.0, 0.02, -0.22), exact_only_aliases=("foot",)),
            RigTemplateNode("toe", ("toe", "toebase", "ball"), rel_offset=(0.0, -0.06, -0.02), exact_only_aliases=("toe", "ball"), metadata={"is_toe_bone": True}),
        ],
    ).with_side(side)


def _part_spine_quadruped() -> RigTemplate:
    return _build_chain(
        "spine_quadruped",
        [
            RigTemplateNode("pelvis", ("pelvis", "hips", "root"), exact_only_aliases=("hips", "root")),
            RigTemplateNode("spine", ("spine", "spinelower", "spine1"), rel_offset=(0.0, -0.22, 0.02)),
            RigTemplateNode("chest", ("chest", "spine2", "spineupper", "thorax"), rel_offset=(0.0, -0.24, 0.02), exact_only_aliases=("thorax",)),
            RigTemplateNode("neck", ("neck", "neck1"), rel_offset=(0.0, -0.14, 0.14)),
        ],
    )


def _part_leg_quadruped_front(side: str = "l") -> RigTemplate:
    return _build_chain(
        "leg_quadruped_front",
        [
            RigTemplateNode("frontupper", ("frontupper", "frontthigh", "frontlegupper", "shoulder"), rel_offset=(0.09, -0.04, -0.10)),
            RigTemplateNode("frontlower", ("frontlower", "frontshin", "frontleglower", "elbow"), rel_offset=(0.0, 0.0, -0.22)),
            RigTemplateNode("frontpaw", ("frontpaw", "frontfoot", "fronthoof"), tip_name="frontpaw_tip", rel_offset=(0.0, -0.05, -0.18)),
        ],
    ).with_side(side)


def _part_leg_quadruped_back(side: str = "l") -> RigTemplate:
    return _build_chain(
        "leg_quadruped_back",
        [
            RigTemplateNode("backupper", ("backupper", "backthigh", "hindthigh", "rearupper"), rel_offset=(0.09, 0.04, -0.10)),
            RigTemplateNode("backlower", ("backlower", "backshin", "hindshin", "rearlower"), rel_offset=(0.0, 0.04, -0.22)),
            RigTemplateNode("backpaw", ("backpaw", "backfoot", "hindfoot", "hindhoof"), tip_name="backpaw_tip", rel_offset=(0.0, -0.05, -0.18)),
        ],
    ).with_side(side)


def _part_wing(side: str = "l") -> RigTemplate:
    return _build_chain(
        "wing",
        [
            RigTemplateNode("wingupper", ("wingupper", "wingarm", "wingbase", "wing1"), rel_offset=(0.24, 0.05, 0.16)),
            RigTemplateNode("wingtip", ("wingtip", "wingfore", "wing2"), tip_name="wingtip_tip", rel_offset=(0.28, 0.08, 0.08)),
        ],
    ).with_side(side)


def _part_tail(segments: int = 3) -> RigTemplate:
    nodes: List[RigTemplateNode] = []
    for i in range(1, max(1, int(segments)) + 1):
        name = f"tail_0{i}"
        aliases = (f"tail0{i}", f"tail{i}") + (("tail",) if i == 1 else ())
        nodes.append(
            RigTemplateNode(
                name,
                aliases,
                tip_name=f"{name}_tip" if i == segments else None,
                rel_offset=(0.0, 0.16, -0.04 if i == 1 else 0.02),
                exact_only_aliases=("tail",) if i == 1 else (),
            )
        )
    return _build_chain("tail", nodes)


def _part_tail_scorpion() -> RigTemplate:
    return _build_chain(
        "tail_scorpion",
        [
            RigTemplateNode("tail_01", ("tail01", "tail1", "metasoma1"), rel_offset=(0.0, 0.14, 0.06)),
            RigTemplateNode("tail_02", ("tail02", "tail2", "metasoma2"), rel_offset=(0.0, 0.12, 0.12)),
            RigTemplateNode("tail_03", ("tail03", "tail3", "metasoma3"), rel_offset=(0.0, 0.04, 0.16)),
            RigTemplateNode("tail_04", ("tail04", "tail4", "metasoma4"), rel_offset=(0.0, -0.08, 0.12)),
            RigTemplateNode("stinger", ("stinger", "telson", "tail05", "tail5"), tip_name="stinger_tip", rel_offset=(0.0, -0.14, 0.02)),
        ],
    )


def _part_spider_leg(index: int = 1, side: str = "l") -> RigTemplate:
    y_spread = (-0.18, -0.06, 0.06, 0.18)[max(0, min(3, index - 1))]
    return _build_chain(
        f"spider_leg_{index}",
        [
            RigTemplateNode(f"leg{index}_coxa", (f"leg{index}coxa", f"leg{index}base"), rel_offset=(0.14, y_spread * 0.5, 0.06)),
            RigTemplateNode(f"leg{index}_femur", (f"leg{index}femur", f"leg{index}upper"), rel_offset=(0.18, y_spread * 0.6, 0.12)),
            RigTemplateNode(f"leg{index}_tibia", (f"leg{index}tibia", f"leg{index}tarsus", f"leg{index}lower"), tip_name=f"leg{index}_tibia_tip", rel_offset=(0.16, y_spread * 0.4, -0.26)),
        ],
    ).with_side(side)


def _part_pincer(side: str = "l") -> RigTemplate:
    return _build_chain(
        "pincer",
        [
            RigTemplateNode("pincer_base", ("pincerbase", "pedipalp1", "clawbase"), rel_offset=(0.12, -0.14, 0.0)),
            RigTemplateNode("pincer_arm", ("pincerarm", "pedipalp2", "clawarm"), rel_offset=(0.10, -0.16, 0.0)),
            RigTemplateNode("pincer_claw", ("pincerclaw", "pedipalp3", "claw"), tip_name="pincer_claw_tip", rel_offset=(-0.04, -0.14, 0.0)),
        ],
    ).with_side(side)


# ==============================================================================
# Full-Creature Templates (Composed from Body Parts)
# ==============================================================================


def _build_humanoid_template(
    *,
    name: str = "humanoid",
    include_fingers: bool = False,
    include_toes: bool = False,
) -> RigTemplate:
    tpl = _part_spine_biped()
    tpl.name = name
    tpl.attach("neck", _part_head_humanoid())
    for s in ("l", "r"):
        tpl.attach("chest", _part_arm(s, with_clavicle=True))
        if include_fingers:
            tpl.attach(f"hand_{s}", _part_hand_fingers(s))
        tpl.attach("pelvis", _part_leg_biped(s))
        if include_toes:
            tpl.attach(f"toe_{s}", _part_foot_toes(s))
    return tpl


def _build_quadruped_template() -> RigTemplate:
    tpl = _part_spine_quadruped()
    tpl.name = "quadruped"
    tpl.attach("neck", _part_head_animal())
    tpl.attach("pelvis", _part_tail(segments=3))
    for s in ("l", "r"):
        tpl.attach("chest", _part_leg_quadruped_front(s))
        tpl.attach("pelvis", _part_leg_quadruped_back(s))
    return tpl


def _build_arachnid_template() -> RigTemplate:
    tpl = RigTemplate(name="arachnid")
    tpl.add_node(RigTemplateNode("cephalothorax", ("cephalothorax", "prosoma", "body"), exact_only_aliases=("body",)))
    tpl.add_node(RigTemplateNode("abdomen", ("abdomen", "opisthosoma"), tip_name="abdomen_tip", rel_offset=(0.0, 0.34, 0.06)), parent="cephalothorax")
    for idx in range(1, 5):
        for s in ("l", "r"):
            tpl.attach("cephalothorax", _part_spider_leg(idx, s))
    return tpl


def _build_scorpion_template() -> RigTemplate:
    tpl = _build_arachnid_template()
    tpl.name = "scorpion"
    for s in ("l", "r"):
        tpl.attach("cephalothorax", _part_pincer(s))
    tpl.attach("abdomen", _part_tail_scorpion())
    return tpl


def _build_wyvern_template() -> RigTemplate:
    tpl = _part_spine_biped()
    tpl.name = "wyvern"
    tpl.attach("neck", _part_head_animal())
    tpl.attach("pelvis", _part_tail(segments=3))
    for s in ("l", "r"):
        tpl.attach("chest", _part_wing(s))
        tpl.attach("pelvis", _part_leg_biped(s))
    return tpl


def _build_chimera_template() -> RigTemplate:
    tpl = _build_quadruped_template()
    tpl.name = "chimera"
    for s in ("l", "r"):
        tpl.attach("chest", _part_wing(s))
    goat = _build_chain(
        "goat_head",
        [
            RigTemplateNode("goatneck", ("goatneck", "neck2"), rel_offset=(0.0, -0.05, 0.16)),
            RigTemplateNode("goathead", ("goathead", "head2"), tip_name="goathead_tip", rel_offset=(0.0, -0.08, 0.12)),
        ],
    )
    tpl.attach("chest", goat)
    return tpl


def _build_centaur_template() -> RigTemplate:
    """Example hybrid composed directly from quadruped + humanoid upper body."""
    tpl = _build_quadruped_template()
    tpl.name = "centaur"
    human_upper = _build_humanoid_template(include_fingers=False).get("chest")
    # Remove quadruped neck/head and graft humanoid upper torso (chest -> neck/head + arms) onto quadruped chest
    tpl.mod("neck", human_upper)
    return tpl


def _build_four_armed_biped_template() -> RigTemplate:
    tpl = _build_humanoid_template(include_fingers=False)
    tpl.name = "four_armed_biped"
    for s in ("l", "r"):
        lower_arm = _part_arm(s, with_clavicle=False).with_prefix("lower_")
        tpl.attach("spine", lower_arm)
    return tpl


# ==============================================================================
# Template Registry (Always returns fresh clones on lookup)
# ==============================================================================


class TemplateRegistry:
    """
    Catalog of built-in body-part and full-creature ``RigTemplate`` graphs.

    Indexing ``templates["horse"]`` always returns a fresh ``.clone()`` so callers
    can freely mutate and compose templates without affecting the global catalog.
    """

    def __init__(self) -> None:
        self._builders: Dict[str, Any] = {}
        self._aliases: Dict[str, str] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        # Full creatures
        self.register("humanoid", lambda: _build_humanoid_template(name="humanoid"), aliases=("bipedal", "biped", "human"))
        self.register(
            "humanoid_fingers",
            lambda: _build_humanoid_template(name="humanoid_fingers", include_fingers=True),
            aliases=("bipedal_fingers", "biped_fingers"),
        )
        self.register(
            "humanoid_full",
            lambda: _build_humanoid_template(name="humanoid_full", include_fingers=True, include_toes=True),
            aliases=("bipedal_full", "humanoid_fingers_toes", "bipedal_fingers_toes"),
        )
        self.register("quadruped", _build_quadruped_template, aliases=("horse", "fox", "canine", "feline", "dog", "cat", "animal"))
        self.register("arachnid", _build_arachnid_template, aliases=("spider",))
        self.register("scorpion", _build_scorpion_template, aliases=("scorpio",))
        self.register("wyvern", _build_wyvern_template, aliases=("dragon",))
        self.register("chimera", _build_chimera_template)
        self.register("centaur", _build_centaur_template, aliases=("kentaurus", "centaurus"))
        self.register("four_armed_biped", _build_four_armed_biped_template, aliases=("four_armed", "multi_arm"))

        # Reusable body parts
        self.register("spine_biped", _part_spine_biped)
        self.register("spine_quadruped", _part_spine_quadruped)
        self.register("head_humanoid", _part_head_humanoid)
        self.register("head_animal", _part_head_animal)
        self.register("arm_l", lambda: _part_arm("l"))
        self.register("arm_r", lambda: _part_arm("r"))
        self.register("arm", lambda: _part_arm("l"))
        self.register("hand_fingers_l", lambda: _part_hand_fingers("l"))
        self.register("hand_fingers_r", lambda: _part_hand_fingers("r"))
        self.register("foot_toes_l", lambda: _part_foot_toes("l"))
        self.register("foot_toes_r", lambda: _part_foot_toes("r"))
        self.register("leg_biped_l", lambda: _part_leg_biped("l"))
        self.register("leg_biped_r", lambda: _part_leg_biped("r"))
        self.register("leg_quadruped_front_l", lambda: _part_leg_quadruped_front("l"))
        self.register("leg_quadruped_front_r", lambda: _part_leg_quadruped_front("r"))
        self.register("leg_quadruped_back_l", lambda: _part_leg_quadruped_back("l"))
        self.register("leg_quadruped_back_r", lambda: _part_leg_quadruped_back("r"))
        self.register("wing_l", lambda: _part_wing("l"))
        self.register("wing_r", lambda: _part_wing("r"))
        self.register("wing", lambda: _part_wing("l"))
        self.register("tail", lambda: _part_tail(3))
        self.register("tail_scorpion", _part_tail_scorpion)
        self.register("spider_leg_l", lambda: _part_spider_leg(1, "l"))
        self.register("spider_leg_r", lambda: _part_spider_leg(1, "r"))
        self.register("pincer_l", lambda: _part_pincer("l"))
        self.register("pincer_r", lambda: _part_pincer("r"))

    def register(
        self,
        name: str,
        builder: Any,
        *,
        aliases: Sequence[str] = (),
    ) -> None:
        key = str(name).strip().lower()
        self._builders[key] = builder
        for al in aliases:
            self._aliases[str(al).strip().lower()] = key

    def list_names(self, *, include_parts: bool = True) -> List[str]:
        creatures = [
            "humanoid",
            "humanoid_fingers",
            "humanoid_full",
            "quadruped",
            "arachnid",
            "scorpion",
            "wyvern",
            "chimera",
            "centaur",
            "four_armed_biped",
        ]
        if not include_parts:
            return [c for c in creatures if c in self._builders]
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
