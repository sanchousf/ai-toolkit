"""Humanoid and multi-armed bipedal rig templates composed from body-part templates."""

from __future__ import annotations

from .base import RigTemplate, register_template
from .parts import (
    part_arm,
    part_foot_toes,
    part_hand_fingers,
    part_head_humanoid,
    part_leg_biped,
    part_spine_biped,
)


def build_humanoid_template(
    *,
    name: str = "humanoid",
    include_fingers: bool = False,
    include_toes: bool = False,
) -> RigTemplate:
    tpl = part_spine_biped()
    tpl.name = name
    tpl.attach("neck", part_head_humanoid())
    for s in ("l", "r"):
        tpl.attach("chest", part_arm(s, with_clavicle=True))
        if include_fingers:
            tpl.attach(f"hand_{s}", part_hand_fingers(s))
        tpl.attach("pelvis", part_leg_biped(s))
        if include_toes:
            tpl.attach(f"toe_{s}", part_foot_toes(s))
    return tpl


def build_four_armed_biped_template() -> RigTemplate:
    tpl = build_humanoid_template(name="four_armed_biped", include_fingers=False)
    for s in ("l", "r"):
        lower_arm = part_arm(s, with_clavicle=False).with_prefix("lower_")
        tpl.attach("spine", lower_arm)
    return tpl


register_template(
    "humanoid",
    lambda: build_humanoid_template(name="humanoid"),
    aliases=("bipedal", "biped", "human"),
    is_creature=True,
)
register_template(
    "humanoid_fingers",
    lambda: build_humanoid_template(name="humanoid_fingers", include_fingers=True),
    aliases=("bipedal_fingers", "biped_fingers"),
    is_creature=True,
)
register_template(
    "humanoid_full",
    lambda: build_humanoid_template(name="humanoid_full", include_fingers=True, include_toes=True),
    aliases=("bipedal_full", "humanoid_fingers_toes", "bipedal_fingers_toes"),
    is_creature=True,
)
register_template(
    "four_armed_biped",
    build_four_armed_biped_template,
    aliases=("four_armed", "multi_arm"),
    is_creature=True,
)
