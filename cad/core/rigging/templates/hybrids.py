"""Hybrid & fantasy creature rig templates (wyvern, chimera, centaur)."""

from __future__ import annotations

from .base import RigTemplate, RigTemplateNode, build_chain, register_template
from .humanoid import build_humanoid_template
from .parts import part_head_animal, part_leg_biped, part_tail, part_wing
from .quadruped import build_quadruped_template


def build_wyvern_template() -> RigTemplate:
    tpl = build_chain(
        "wyvern",
        [
            RigTemplateNode("pelvis", ("pelvis", "hips", "hip", "root"), exact_only_aliases=("hip", "hips", "root")),
            RigTemplateNode("spine", ("spinelower", "spine1", "spine"), rel_offset=(0.0, -0.06, 0.12)),
            RigTemplateNode("chest", ("chest", "spine2", "spineupper", "thorax"), rel_offset=(0.0, -0.08, 0.14), exact_only_aliases=("thorax",)),
            RigTemplateNode("neck", ("neck", "neck1"), rel_offset=(0.0, -0.10, 0.16)),
        ],
    )
    tpl.attach("neck", part_head_animal())
    tpl.attach("pelvis", part_tail(segments=3))
    for s in ("l", "r"):
        tpl.attach("chest", part_wing(s))
        tpl.attach("pelvis", part_leg_biped(s))
    return tpl.set_landmark_profile("branch_guided")


def build_chimera_template() -> RigTemplate:
    tpl = build_quadruped_template()
    tpl.name = "chimera"
    for s in ("l", "r"):
        tpl.attach("chest", part_wing(s))
    goat = build_chain(
        "goat_head",
        [
            RigTemplateNode("goatneck", ("goatneck", "neck2"), rel_offset=(0.0, -0.05, 0.16)),
            RigTemplateNode("goathead", ("goathead", "head2"), tip_name="goathead_tip", rel_offset=(0.0, -0.08, 0.12)),
        ],
    )
    tpl.attach("chest", goat)
    return tpl


def build_centaur_template() -> RigTemplate:
    """Hybrid composed directly from quadruped lower body + humanoid upper body."""
    tpl = build_quadruped_template()
    tpl.name = "centaur"
    human_upper = build_humanoid_template(include_fingers=False).get("chest")
    tpl.mod("neck", human_upper)
    return tpl


register_template(
    "wyvern",
    build_wyvern_template,
    aliases=("dragon",),
    is_creature=True,
)
register_template(
    "chimera",
    build_chimera_template,
    is_creature=True,
)
register_template(
    "centaur",
    build_centaur_template,
    aliases=("kentaurus", "centaurus"),
    is_creature=True,
)
