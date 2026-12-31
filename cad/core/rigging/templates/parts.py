"""
Reusable Body-Part Rig Templates.

Each body-part template declares its own part-level ``landmark_profile`` reference
(e.g. ``biped_torso``, ``humanoid_head``, ``biped_arm``, ``hand_fingers``, ``biped_leg``,
``quadruped_torso``, ``quadruped_leg``, ``animal_head``, ``tail``, ``arachnid_leg``).
When full creatures or hybrids are composed from these parts, their landmark detectors
compose automatically in topological order.
"""

from __future__ import annotations

from typing import List, Optional

from .base import RigTemplate, RigTemplateNode, build_chain, register_template


def part_spine_biped() -> RigTemplate:
    return build_chain(
        "spine_biped",
        [
            RigTemplateNode("pelvis", ("pelvis", "hips", "hip", "root"), exact_only_aliases=("hip", "hips", "root")),
            RigTemplateNode("spine", ("spinelower", "spine1", "spine"), rel_offset=(0.0, 0.0, 0.09)),
            RigTemplateNode("chest", ("chest", "spine2", "spineupper", "upperchest", "thorax"), rel_offset=(0.0, 0.0, 0.14), exact_only_aliases=("thorax",)),
            RigTemplateNode("neck", ("neck", "neck1"), rel_offset=(0.0, 0.0, 0.09)),
        ],
        landmark_profile="biped_torso",
    )


def part_head_humanoid() -> RigTemplate:
    tpl = RigTemplate(name="head_humanoid")
    tpl.add_node(RigTemplateNode("chin", ("head",), tip_name="head_top", rel_offset=(0.0, 0.0, 0.05), bone_name="Head"))
    tpl.add_node(RigTemplateNode("jaw", ("jaw", "mandible", "chin"), tip_name="jaw_tip", rel_offset=(0.0, -0.05, 0.01), bone_name="Jaw", bend_axis=(1.0, 0.0, 0.0), center_on_sdf=False), parent="chin")
    tpl.add_node(RigTemplateNode("mouth_l", ("mouth", "lip", "mouthcorner"), side="l", rel_offset=(0.025, -0.04, 0.005), bone_name="Mouth_L", leaf_length_frac=0.010, center_on_sdf=False), parent="jaw")
    tpl.add_node(RigTemplateNode("mouth_r", ("mouth", "lip", "mouthcorner"), side="r", rel_offset=(-0.025, -0.04, 0.005), bone_name="Mouth_R", leaf_length_frac=0.010, center_on_sdf=False), parent="jaw")
    tpl.add_node(RigTemplateNode("eye_l", ("eye", "eyeball"), side="l", rel_offset=(0.028, -0.06, 0.065), bone_name="Eye_L", leaf_length_frac=0.018, center_on_sdf=False), parent="chin")
    tpl.add_node(RigTemplateNode("eye_r", ("eye", "eyeball"), side="r", rel_offset=(-0.028, -0.06, 0.065), bone_name="Eye_R", leaf_length_frac=0.018, center_on_sdf=False), parent="chin")
    return tpl.set_landmark_profile("humanoid_head")


def part_head_animal() -> RigTemplate:
    tpl = RigTemplate(name="head_animal")
    tpl.add_node(RigTemplateNode("chin", ("head",), tip_name="head_top", rel_offset=(0.0, -0.12, 0.04), bone_name="Head"))
    tpl.add_node(RigTemplateNode("ear_l", ("ear",), side="l", tip_name="ear_tip_l", rel_offset=(0.06, 0.02, 0.09)), parent="chin")
    tpl.add_node(RigTemplateNode("ear_r", ("ear",), side="r", tip_name="ear_tip_r", rel_offset=(-0.06, 0.02, 0.09)), parent="chin")
    return tpl.set_landmark_profile("animal_head")


def part_arm(side: str = "l", *, with_clavicle: bool = True) -> RigTemplate:
    nodes: List[RigTemplateNode] = []
    if with_clavicle:
        nodes.append(
            RigTemplateNode(
                "clavicle",
                ("clavicle", "collar", "shoulder"),
                rel_offset=(0.05, 0.0, 0.03),
                exact_only_aliases=("shoulder",),
                bone_name="Clavicle",
                metadata={"optional_in_fill": True},
            )
        )
    nodes.extend([
        RigTemplateNode(
            "shoulder",
            ("upperarm", "arm", "humerus"),
            rel_offset=(0.11, 0.0, 0.02),
            exact_only_aliases=("arm",),
            bone_name="UpperArm",
            hinge_group="arm",
            bridge_bone_name="Clavicle" if with_clavicle else None,
        ),
        RigTemplateNode(
            "elbow",
            ("forearm", "lowerarm", "elbow"),
            rel_offset=(0.14, 0.01, -0.06),
            bone_name="Forearm",
            hinge_group="arm",
        ),
        RigTemplateNode(
            "wrist",
            ("hand", "wrist"),
            tip_name="hand",
            rel_offset=(0.14, -0.01, -0.06),
            exact_only_aliases=("hand",),
            bone_name="Hand",
            bend_direction=(-1.0, 0.0, 0.0),
            orient_digits=True,
        ),
        RigTemplateNode(
            "hand",
            ("palm", "handpalm", "metacarpal"),
            rel_offset=(0.025, -0.01, -0.015),
            exact_only_aliases=("palm",),
            metadata={"is_hand_palm": True},
        ),
    ])
    return build_chain("arm", nodes, landmark_profile="biped_arm").with_side(side)


def part_hand_fingers(side: str = "l") -> RigTemplate:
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
                bone_name=f"{fname.capitalize()}{idx + 1}_{side.upper()}",
                bend_direction=(-x_sign, 0.0, 0.0),
                metadata={"finger_name": fname.capitalize(), "finger_index": idx, "is_finger": True},
            )
            tpl.add_node(nd, parent=prev)
            prev = nd.name
    return tpl.set_landmark_profile("hand_fingers")


def part_foot_toes(side: str = "l") -> RigTemplate:
    """5-toe foot template (BigToe..PinkyToe) attachable under ``toe_<side>``."""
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


def part_leg_biped(side: str = "l") -> RigTemplate:
    return build_chain(
        "leg_biped",
        [
            RigTemplateNode("hip", ("thigh", "upleg", "upperleg", "hip"), rel_offset=(0.07, 0.0, -0.03), exact_only_aliases=("hip",), bone_name="Thigh", bend_axis=(1.0, 0.0, 0.0), hinge_group="leg"),
            RigTemplateNode("knee", ("shin", "lowerleg", "calf", "leg", "knee"), rel_offset=(0.01, -0.01, -0.22), exact_only_aliases=("leg",), bone_name="Shin", bend_axis=(1.0, 0.0, 0.0), hinge_group="leg"),
            RigTemplateNode("ankle", ("foot", "ankle"), tip_name="toe", rel_offset=(0.0, 0.02, -0.22), exact_only_aliases=("foot",), bone_name="Foot", bend_axis=(1.0, 0.0, 0.0), hinge_group="leg"),
            RigTemplateNode("toe", ("toe", "toebase", "ball"), rel_offset=(0.0, -0.06, -0.02), exact_only_aliases=("toe", "ball"), bend_axis=(1.0, 0.0, 0.0), metadata={"is_toe_bone": True}),
        ],
        landmark_profile="biped_leg",
    ).with_side(side)


def part_spine_quadruped() -> RigTemplate:
    return build_chain(
        "spine_quadruped",
        [
            RigTemplateNode("pelvis", ("pelvis", "hips", "root"), exact_only_aliases=("hips", "root")),
            RigTemplateNode("spine", ("spine", "spinelower", "spine1"), rel_offset=(0.0, -0.22, 0.02)),
            RigTemplateNode("chest", ("chest", "spine2", "spineupper", "thorax"), rel_offset=(0.0, -0.24, 0.02), exact_only_aliases=("thorax",)),
            RigTemplateNode("neck", ("neck", "neck1"), rel_offset=(0.0, -0.14, 0.14)),
        ],
        landmark_profile="quadruped_torso",
    )


def part_leg_quadruped_front(side: str = "l") -> RigTemplate:
    return build_chain(
        "leg_quadruped_front",
        [
            RigTemplateNode("frontupper", ("frontupper", "frontthigh", "frontlegupper", "shoulder"), rel_offset=(0.12, -0.02, -0.10), bend_axis=(1.0, 0.0, 0.0), hinge_group="frontleg"),
            RigTemplateNode("frontlower", ("frontlower", "frontshin", "frontleglower", "elbow"), rel_offset=(0.0, 0.0, -0.22), bend_axis=(1.0, 0.0, 0.0), hinge_group="frontleg"),
            RigTemplateNode("frontpaw", ("frontpaw", "frontfoot", "fronthoof"), tip_name="frontpaw_tip", rel_offset=(0.0, -0.02, -0.18), bend_axis=(1.0, 0.0, 0.0), hinge_group="frontleg"),
        ],
        landmark_profile="branch_guided",
    ).with_side(side)


def part_leg_quadruped_back(side: str = "l") -> RigTemplate:
    return build_chain(
        "leg_quadruped_back",
        [
            RigTemplateNode("backupper", ("backupper", "hindupper", "backthigh", "hindthigh", "rearupper"), rel_offset=(0.12, 0.02, -0.10), bend_axis=(1.0, 0.0, 0.0), hinge_group="backleg"),
            RigTemplateNode("backlower", ("backlower", "hindlower", "backshin", "hindshin", "rearlower"), rel_offset=(0.0, 0.04, -0.22), bend_axis=(1.0, 0.0, 0.0), hinge_group="backleg"),
            RigTemplateNode("backpaw", ("backpaw", "hindpaw", "backfoot", "hindfoot", "hindhoof"), tip_name="backpaw_tip", rel_offset=(0.0, -0.02, -0.18), bend_axis=(1.0, 0.0, 0.0), hinge_group="backleg"),
        ],
        landmark_profile="branch_guided",
    ).with_side(side)


def part_wing(side: str = "l") -> RigTemplate:
    return build_chain(
        "wing",
        [
            RigTemplateNode("wingupper", ("wingupper", "wingarm", "wingbase", "wing1"), rel_offset=(0.24, 0.04, 0.14)),
            RigTemplateNode("wingtip", ("wingtip", "wingfore", "wing2"), tip_name="wingtip_tip", rel_offset=(0.28, 0.06, 0.06)),
        ],
        landmark_profile="branch_guided",
    ).with_side(side)


def part_tail(segments: int = 3) -> RigTemplate:
    nodes: List[RigTemplateNode] = []
    for i in range(1, max(1, int(segments)) + 1):
        name = f"tail_0{i}"
        aliases = (f"tail0{i}", f"tail{i}") + (("tail",) if i == 1 else ())
        nodes.append(
            RigTemplateNode(
                name,
                aliases,
                tip_name=f"{name}_tip" if i == segments else None,
                rel_offset=(0.0, 0.05 if i == 1 else 0.15, -0.02 if i == 1 else 0.02),
                exact_only_aliases=("tail",) if i == 1 else (),
            )
        )
    return build_chain("tail", nodes, landmark_profile="branch_guided")


def part_tail_scorpion() -> RigTemplate:
    return build_chain(
        "tail_scorpion",
        [
            RigTemplateNode("tail_01", ("tail01", "tail1", "metasoma1"), rel_offset=(0.0, 0.14, 0.06)),
            RigTemplateNode("tail_02", ("tail02", "tail2", "metasoma2"), rel_offset=(0.0, 0.12, 0.12)),
            RigTemplateNode("tail_03", ("tail03", "tail3", "metasoma3"), rel_offset=(0.0, 0.04, 0.16)),
            RigTemplateNode("tail_04", ("tail04", "tail4", "metasoma4"), rel_offset=(0.0, -0.08, 0.12)),
            RigTemplateNode("stinger", ("stinger", "telson", "tail05", "tail5"), tip_name="stinger_tip", rel_offset=(0.0, -0.14, 0.02)),
        ],
        landmark_profile="branch_guided",
    )


def part_spider_leg(index: int = 1, side: str = "l") -> RigTemplate:
    y_spread = (-0.18, -0.06, 0.06, 0.18)[max(0, min(3, index - 1))]
    return build_chain(
        f"spider_leg_{index}",
        [
            RigTemplateNode(f"leg{index}_coxa", (f"leg{index}coxa", f"leg{index}base"), rel_offset=(0.14, y_spread * 0.5, 0.06)),
            RigTemplateNode(f"leg{index}_femur", (f"leg{index}femur", f"leg{index}upper"), rel_offset=(0.18, y_spread * 0.6, 0.12)),
            RigTemplateNode(f"leg{index}_tibia", (f"leg{index}tibia", f"leg{index}tarsus", f"leg{index}lower"), tip_name=f"leg{index}_tibia_tip", rel_offset=(0.16, y_spread * 0.4, -0.26)),
        ],
        landmark_profile="branch_guided",
    ).with_side(side)


def part_pincer(side: str = "l") -> RigTemplate:
    return build_chain(
        "pincer",
        [
            RigTemplateNode("pincer_base", ("pincerbase", "pedipalp1", "clawbase"), rel_offset=(0.12, -0.14, 0.0)),
            RigTemplateNode("pincer_arm", ("pincerarm", "pedipalp2", "clawarm"), rel_offset=(0.10, -0.16, 0.0)),
            RigTemplateNode("pincer_claw", ("pincerclaw", "pedipalp3", "claw"), tip_name="pincer_claw_tip", rel_offset=(-0.04, -0.14, 0.0)),
        ],
    ).with_side(side)


# Self-register all reusable body-part templates
register_template("spine_biped", part_spine_biped)
register_template("spine_quadruped", part_spine_quadruped)
register_template("head_humanoid", part_head_humanoid)
register_template("head_animal", part_head_animal)
register_template("arm_l", lambda: part_arm("l"))
register_template("arm_r", lambda: part_arm("r"))
register_template("arm", lambda: part_arm("l"))
register_template("hand_fingers_l", lambda: part_hand_fingers("l"))
register_template("hand_fingers_r", lambda: part_hand_fingers("r"))
register_template("foot_toes_l", lambda: part_foot_toes("l"))
register_template("foot_toes_r", lambda: part_foot_toes("r"))
register_template("leg_biped_l", lambda: part_leg_biped("l"))
register_template("leg_biped_r", lambda: part_leg_biped("r"))
register_template("leg_quadruped_front_l", lambda: part_leg_quadruped_front("l"))
register_template("leg_quadruped_front_r", lambda: part_leg_quadruped_front("r"))
register_template("leg_quadruped_back_l", lambda: part_leg_quadruped_back("l"))
register_template("leg_quadruped_back_r", lambda: part_leg_quadruped_back("r"))
register_template("wing_l", lambda: part_wing("l"))
register_template("wing_r", lambda: part_wing("r"))
register_template("wing", lambda: part_wing("l"))
register_template("tail", lambda: part_tail(3))
register_template("tail_scorpion", part_tail_scorpion)
register_template("spider_leg_l", lambda: part_spider_leg(1, "l"))
register_template("spider_leg_r", lambda: part_spider_leg(1, "r"))
register_template("pincer_l", lambda: part_pincer("l"))
register_template("pincer_r", lambda: part_pincer("r"))
