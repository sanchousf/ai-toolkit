"""Arachnid (8-legged spider & scorpion) rig templates composed from body-part templates."""

from __future__ import annotations

from .base import RigTemplate, RigTemplateNode, register_template
from .parts import part_pincer, part_spider_leg, part_tail_scorpion


def build_arachnid_template() -> RigTemplate:
    tpl = RigTemplate(name="arachnid")
    tpl.add_node(
        RigTemplateNode(
            "cephalothorax",
            ("cephalothorax", "prosoma", "body"),
            exact_only_aliases=("body",),
            landmark_profile="arachnid_body",
        )
    )
    tpl.add_node(
        RigTemplateNode(
            "abdomen",
            ("abdomen", "opisthosoma"),
            tip_name="abdomen_tip",
            rel_offset=(0.0, 0.34, 0.06),
            landmark_profile="arachnid_body",
        ),
        parent="cephalothorax",
    )
    for idx in range(1, 5):
        for s in ("l", "r"):
            tpl.attach("cephalothorax", part_spider_leg(idx, s))
    return tpl


def build_scorpion_template() -> RigTemplate:
    tpl = build_arachnid_template()
    tpl.name = "scorpion"
    for s in ("l", "r"):
        tpl.attach("cephalothorax", part_pincer(s))
    tpl.attach("abdomen", part_tail_scorpion())
    return tpl


register_template(
    "arachnid",
    build_arachnid_template,
    aliases=("spider",),
    is_creature=True,
)
register_template(
    "scorpion",
    build_scorpion_template,
    aliases=("scorpio",),
    is_creature=True,
)
