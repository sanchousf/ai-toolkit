"""Bipedal arm landmark detector (profile ``'biped_arm'``) supporting single and multi-arm rigs."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from ...analysis.anatomy import scan_sections
from ._scan_cache import get_biped_z_analysis
from .base import BaseLandmarkDetector, LandmarkContext, mirror_side_landmarks


def _partition_stacked_arm_verts(arm_verts: np.ndarray, num_arms: int) -> List[np.ndarray]:
    """
    Partition lateral arm vertices into ``num_arms`` stacked bands (ordered top-to-bottom)
    by splitting Z within X bins. Works for both single watertight meshes and multi-mesh
    models in T-pose, A-pose, or parallel multi-arm poses.
    """
    if num_arms <= 1 or len(arm_verts) == 0:
        return [arm_verts]

    x_vals = arm_verts[:, 0]
    x_min, x_max = float(x_vals.min()), float(x_vals.max())
    if x_max - x_min < 1e-3:
        return [arm_verts for _ in range(num_arms)]

    num_bins = 10
    edges = np.linspace(x_min, x_max + 1e-5, num_bins + 1)
    buckets: List[List[np.ndarray]] = [[] for _ in range(num_arms)]

    for bi in range(num_bins):
        mask = (x_vals >= edges[bi]) & (x_vals < edges[bi + 1])
        pts = arm_verts[mask]
        if len(pts) == 0:
            continue
        z_vals = pts[:, 2]
        z_lo, z_hi = float(z_vals.min()), float(z_vals.max())
        if z_hi - z_lo < 1e-3:
            buckets[0].append(pts)
            continue
        # Split [z_lo, z_hi] into num_arms equal bands from top (index 0) to bottom (index num_arms-1)
        z_edges = np.linspace(z_hi, z_lo, num_arms + 1)
        for ai in range(num_arms):
            hi_b = z_edges[ai] + (1e-5 if ai == 0 else 0.0)
            lo_b = z_edges[ai + 1] - (1e-5 if ai == num_arms - 1 else 0.0)
            sub = pts[(z_vals <= hi_b) & (z_vals >= lo_b)]
            if len(sub) > 0:
                buckets[ai].append(sub)

    return [
        np.vstack(parts) if parts else np.zeros((0, 3), dtype=np.float64)
        for parts in buckets
    ]


class BipedArmLandmarkDetector(BaseLandmarkDetector):
    """
    T-pose / A-pose agnostic landmark detector for bipedal arms.

    Inspects ``ctx.target_nodes`` to discover every left-side arm chain (both standard
    ``shoulder_l``..``hand_l`` and prefixed chains like ``lower_shoulder_l``..``lower_hand_l``
    on multi-armed hybrids), partitions stacked arms top-to-bottom, and detects each arm's
    shoulder, elbow, wrist, and hand independently.
    """

    profile = "biped_arm"
    priority = 40

    def _discover_arm_chains(
        self,
        ctx: LandmarkContext,
        default_chest_z: float,
    ) -> List[Tuple[str, float, Optional[np.ndarray]]]:
        """
        Return ``[(prefix, anchor_z, anchor_pos), ...]`` sorted top-to-bottom by ``anchor_z``.
        """
        tpl = ctx.template
        chains: List[Tuple[str, float, Optional[np.ndarray]]] = []
        seen_prefixes = set()

        for nkey in ctx.target_nodes:
            if not nkey.endswith("shoulder_l"):
                continue
            prefix = nkey[: -len("shoulder_l")]
            if prefix in seen_prefixes:
                continue
            seen_prefixes.add(prefix)

            # Walk up parents past optional clavicle to find torso anchor in existing_landmarks
            anchor_pos: Optional[np.ndarray] = None
            cur = nkey
            for _ in range(4):
                parents = tpl.parents_of(cur)
                if not parents:
                    break
                p = parents[0]
                if p in ctx.existing_landmarks:
                    anchor_pos = np.asarray(ctx.existing_landmarks[p], dtype=np.float64)
                    break
                cur = p

            anchor_z = float(anchor_pos[2]) if anchor_pos is not None else default_chest_z
            chains.append((prefix, anchor_z, anchor_pos))

        if not chains:
            chest_anchor = None
            for ck in ("chest_2", "chest"):
                if ck in ctx.existing_landmarks:
                    chest_anchor = np.asarray(ctx.existing_landmarks[ck], dtype=np.float64)
                    break
            az = float(chest_anchor[2]) if chest_anchor is not None else default_chest_z
            chains.append(("", az, chest_anchor))

        # Top-to-bottom order (highest torso anchor first)
        chains.sort(key=lambda item: (-item[1], item[0]))
        return chains

    def _detect_single_arm(
        self,
        ctx: LandmarkContext,
        info: Dict,
        arm_verts: np.ndarray,
        *,
        z_anchor: float,
        y_anchor: float,
        z_neck: float,
        multi_arm: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        all_v = ctx.all_v
        primary_mesh = ctx.primary_mesh
        H = info["H"]
        sym_x = info["sym_x"]
        torso_hw = info["torso_hw"]
        facing_sign = info["facing_sign"]

        sh_x = sym_x + torso_hw * 1.05
        if multi_arm and len(arm_verts) > 10:
            # Scope shoulder search to this arm's own partitioned vertices near the torso
            sh_band = arm_verts[arm_verts[:, 0] <= sym_x + torso_hw * 1.45]
            if len(sh_band) > 5:
                sh_z = float(np.median(sh_band[:, 2]))
                sh_y = float(np.median(sh_band[:, 1]))
            else:
                sh_z = z_anchor
                sh_y = y_anchor
        else:
            sh_band = all_v[
                (all_v[:, 0] >= sym_x + torso_hw * 0.85)
                & (all_v[:, 0] <= sym_x + torso_hw * 1.35)
                & (all_v[:, 2] >= z_anchor - 0.08 * H)
                & (all_v[:, 2] <= z_neck + 0.03 * H)
            ]
            if len(sh_band) > 10:
                sh_z_top = float(np.percentile(sh_band[:, 2], 95))
                sh_z_bot = float(np.percentile(sh_band[:, 2], 15))
                sh_z = sh_z_bot + 0.62 * (sh_z_top - sh_z_bot)
                sh_y = float(np.median(sh_band[:, 1]))
            else:
                sh_z = z_neck - 0.038 * H
                sh_y = y_anchor
        shoulder_l = np.array([sh_x, sh_y, sh_z], dtype=np.float64)

        if len(arm_verts) > 10:
            dists_from_sh = np.linalg.norm(arm_verts - shoulder_l[None, :], axis=1)
            far_idx = int(np.argmax(dists_from_sh))
            hand_tip = arm_verts[far_idx].copy()
            arm_span = float(dists_from_sh[far_idx])
            arm_dir = (hand_tip - shoulder_l) / max(1e-6, arm_span)

            if multi_arm:
                # Use partitioned arm vertices directly so oblique slices never jump to an adjacent arm
                proj = (arm_verts - shoulder_l[None, :]) @ arm_dir

                def _arm_band_centroid(frac: float, half_w: float = 0.08) -> np.ndarray:
                    t_c = frac * arm_span
                    band = arm_verts[np.abs(proj - t_c) <= half_w * arm_span]
                    if len(band) >= 3:
                        return np.median(band, axis=0).astype(np.float64)
                    return shoulder_l + arm_dir * t_c

                elbow_l = _arm_band_centroid(0.42)
                wrist_l = _arm_band_centroid(0.78)
            else:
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

            hand_vec = hand_tip - wrist_l
            hand_len = max(1e-3, float(np.linalg.norm(hand_vec)))
            hand_dir = hand_vec / hand_len
            hand_l = wrist_l + hand_dir * (0.35 * hand_len)
        else:
            elbow_l = shoulder_l + np.array([0.12 * H, 0.0, -0.10 * H])
            wrist_l = elbow_l + np.array([0.10 * H, facing_sign * 0.04 * H, -0.10 * H])
            hand_l = wrist_l + np.array([0.02 * H, facing_sign * 0.01 * H, -0.02 * H])

        return shoulder_l, elbow_l, wrist_l, hand_l

    def detect(self, ctx: LandmarkContext) -> Dict[str, np.ndarray]:
        info = get_biped_z_analysis(ctx)
        all_v = ctx.all_v
        H = info["H"]
        sym_x = info["sym_x"]
        torso_hw = info["torso_hw"]
        z_crotch = info["z_crotch"]

        z_neck = float(ctx.existing_landmarks["neck"][2]) if "neck" in ctx.existing_landmarks else info["z_neck"]
        default_chest_z = z_neck - 0.055 * H
        chains = self._discover_arm_chains(ctx, default_chest_z)

        # Multi-arm rigs (4-armed, 6-armed, arbitrary 3D arms): use the geodesic branch tree
        # so each arm chain claims its own exclusive 3D limb branch without ever jumping
        # between adjacent arms.
        if len(chains) > 1:
            from ..branch_tree import match_template_to_branch_tree
            from .branch_guided import get_or_build_branch_tree

            tree = get_or_build_branch_tree(ctx)
            if len(tree.nodes) >= 6:
                matched = match_template_to_branch_tree(
                    ctx.template,
                    tree,
                    existing_landmarks=ctx.existing_landmarks,
                    height_mm=ctx.height_mm,
                    symmetry_axis=ctx.symmetry_axis,
                    symmetry_center=ctx.symmetry_center,
                )
                arm_hits = {k: v for k, v in matched.items() if k in ctx.target_nodes}
                if arm_hits:
                    return arm_hits

        min_anchor_z = min(az for _, az, _ in chains)
        arm_z_min = max(z_crotch - 0.16 * H, min_anchor_z - 0.42 * H)
        arm_mask = (all_v[:, 0] > sym_x + torso_hw * 0.90) & (all_v[:, 2] > arm_z_min)
        all_arm_verts = all_v[arm_mask]

        multi_arm = len(chains) > 1
        partitions = _partition_stacked_arm_verts(all_arm_verts, len(chains))

        pins: Dict[str, np.ndarray] = {}
        for (prefix, anchor_z, anchor_pos), part_verts in zip(chains, partitions):
            y_anchor = float(anchor_pos[1]) if anchor_pos is not None else info["y_neck"]
            sh, el, wr, ha = self._detect_single_arm(
                ctx,
                info,
                part_verts,
                z_anchor=anchor_z,
                y_anchor=y_anchor,
                z_neck=z_neck,
                multi_arm=multi_arm,
            )
            pins[f"{prefix}shoulder_l"] = sh
            pins[f"{prefix}elbow_l"] = el
            pins[f"{prefix}wrist_l"] = wr
            pins[f"{prefix}hand_l"] = ha

        return mirror_side_landmarks(pins, ctx.symmetry_axis, sym_x)
