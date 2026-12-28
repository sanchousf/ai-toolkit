"""
Out-of-process OS-sandboxed scene execution runtime.
"""

from __future__ import annotations

from .backends import (
    ProcessFallbackBackend,
    SandboxBackend,
    SandboxPolicy,
    SandboxedProcess,
    get_default_backend,
)
from .protocol import (
    deserialize_model,
    recv_frame,
    send_frame,
    serialize_model,
)
from .entry import (
    is_package_file,
    is_static_3d_asset,
    load_sandboxed_scene_from_code,
    load_sandboxed_scene_from_file,
    load_sandboxed_scene_from_package,
)
from .proxy import SandboxSceneProxy
from .runner import SandboxSceneError, SceneSandboxRunner, eval_rig_template_sandboxed

__all__ = [
    "SandboxPolicy",
    "SandboxedProcess",
    "SandboxBackend",
    "ProcessFallbackBackend",
    "get_default_backend",
    "serialize_model",
    "deserialize_model",
    "send_frame",
    "recv_frame",
    "SandboxSceneError",
    "SceneSandboxRunner",
    "SandboxSceneProxy",
    "eval_rig_template_sandboxed",
    "is_package_file",
    "is_static_3d_asset",
    "load_sandboxed_scene_from_code",
    "load_sandboxed_scene_from_package",
    "load_sandboxed_scene_from_file",
]
