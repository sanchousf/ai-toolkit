"""Composite bipedal landmark detector (profile ``'biped'``) composed from part detectors."""

from __future__ import annotations

from .base import CompositeLandmarkDetector


class BipedLandmarkDetector(CompositeLandmarkDetector):
    """Composite detector combining ``biped_torso``, ``biped_leg``, ``humanoid_head``, ``biped_arm``, and ``hand_fingers``."""

    profile = "biped"
    aliases = ("humanoid",)
    priority = 40
    parts = ("biped_torso", "biped_leg", "humanoid_head", "biped_arm", "hand_fingers")
