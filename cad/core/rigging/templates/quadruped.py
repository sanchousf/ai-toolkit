"""Quadruped (4-legged animal) rig template composed from body-part templates."""

from __future__ import annotations

from .base import RigTemplate, register_template
from .parts import (
    part_head_animal,
    part_leg_quadruped_back,
    part_leg_quadruped_front,
    part_spine_quadruped,
    part_tail,
)


def build_quadruped_template() -> RigTemplate:
    tpl = part_spine_quadruped()
    tpl.name = "quadruped"
    tpl.attach("neck", part_head_animal())
    tpl.attach("pelvis", part_tail(segments=3))
    for s in ("l", "r"):
        tpl.attach("chest", part_leg_quadruped_front(s))
        tpl.attach("pelvis", part_leg_quadruped_back(s))
    return tpl


register_template(
    "quadruped",
    build_quadruped_template,
    aliases=("horse", "fox", "canine", "feline", "dog", "cat", "animal"),
    is_creature=True,
)
