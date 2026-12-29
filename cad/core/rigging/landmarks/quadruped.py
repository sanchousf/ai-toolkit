"""Composite quadruped landmark detector (profile ``'quadruped'``) composed from part detectors."""

from __future__ import annotations

from .base import CompositeLandmarkDetector


class QuadrupedLandmarkDetector(CompositeLandmarkDetector):
    """Composite detector combining ``quadruped_torso``, ``animal_head``, ``tail``, and ``quadruped_leg``."""

    profile = "quadruped"
    aliases = ("horse", "fox", "canine", "feline")
    priority = 30
    parts = ("quadruped_torso", "animal_head", "tail", "quadruped_leg")
