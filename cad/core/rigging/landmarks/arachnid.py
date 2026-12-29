"""Composite arachnid landmark detector (profile ``'arachnid'``) composed from part detectors."""

from __future__ import annotations

from .base import CompositeLandmarkDetector


class ArachnidLandmarkDetector(CompositeLandmarkDetector):
    """Composite detector combining ``arachnid_body`` and ``branch_guided`` (8 radial legs)."""

    profile = "arachnid"
    aliases = ("spider",)
    priority = 30
    parts = ("arachnid_body", "branch_guided")
