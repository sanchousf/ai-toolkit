"""
``SandboxSceneProxy`` — a ``BaseScene`` adapter backed by an isolated ``SceneSandboxRunner``.

Allows ``SceneViewerApp``, ``cad-save``, ``cad-check``, and ``cad-bridge`` to interact
with out-of-process sandboxed scenes using the standard ``BaseScene`` interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from cad.core.geometry.object import MeshObject
from cad.scene.base import BaseScene
from .runner import SceneSandboxRunner


class SandboxSceneProxy(BaseScene):
    """
    Host-side proxy for a scene executing inside an isolated OS-sandboxed worker.
    """

    def __init__(
        self,
        runner: SceneSandboxRunner,
        init_data: Dict[str, Any],
        *,
        source_path: Optional[Path] = None,
        package_path: Optional[Path] = None,
        scene_key: Optional[str] = None,
        warning_banner: Optional[str] = None,
        integrity_status: Optional[str] = None,
        signature_status: Optional[str] = None,
        signature_signer: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._runner = runner
        self.name: str = str(init_data.get("scene_name", "Sandboxed Scene"))
        self._ui_spec: Dict[str, Any] = dict(init_data.get("ui_spec") or {"version": 1, "controls": [], "params": {}, "actions": []})
        self._ui_updates: Dict[str, Dict[str, Any]] = dict(init_data.get("ui_updates") or {})
        self._ui_dirty: bool = False
        self._params: Dict[str, Any] = dict(init_data.get("params") or {})
        self.is_animated: bool = bool(init_data.get("is_animated", False))
        self.model: Optional[MeshObject] = init_data.get("model")
        self.last_update_was_delta: bool = False
        self.source_path: Optional[Path] = source_path
        self.package_path: Optional[Path] = package_path
        self.scene_key: str = scene_key or self.name
        self.sandbox_tier: str = runner.policy.tier
        self.sandbox_backend: str = runner.backend_name
        self.isolation_warning: Optional[str] = runner.isolation_warning
        self.integrity_status: Optional[str] = integrity_status
        self.signature_status: Optional[str] = signature_status
        self.signature_signer: Optional[str] = signature_signer
        self.warning_banner: Optional[str] = None
        if warning_banner:
            self.add_warning(warning_banner)
        if self.isolation_warning:
            self.add_warning(self.isolation_warning)

    def add_warning(self, message: Optional[str]) -> None:
        """
        Append a visible warning banner message without overwriting existing warnings.

        Args:
            message: Warning message text to append to ``self.warning_banner`` (ignored if empty or duplicate).
        """
        if not message:
            return
        if not self.warning_banner:
            self.warning_banner = message
        elif message not in self.warning_banner:
            self.warning_banner = f"{self.warning_banner} | {message}"

    def _uses_declarative_ui(self) -> bool:
        return True

    def get_ui_spec(self) -> Dict[str, Any]:
        """Return the cached declarative ``SceneUI`` specification from the sandboxed worker."""
        return self._ui_spec

    def build_ui_spec(self) -> Dict[str, Any]:
        """Return the declarative ``SceneUI`` specification (alias for ``get_ui_spec``)."""
        return self._ui_spec

    def eval_rig_template(self, code: str) -> Dict[str, Any]:
        """Evaluate Python rig-template code inside this scene's running OS-sandboxed worker."""
        return self._runner.eval_rig_template(code)

    def detect_rig_landmarks(
        self,
        profile: str,
        context_dict: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Invoke a scene-registered rig landmark detector inside this scene's OS-sandboxed worker."""
        return self._runner.detect_rig_landmarks(profile, context_dict)

    def get_params(self) -> Dict[str, Any]:
        """Return a shallow copy of the current scene parameter dictionary."""
        return dict(self._params)

    def _sync_runner_ui_delta(self) -> None:
        self._ui_updates = dict(getattr(self._runner, "last_ui_updates", {}) or {})
        if getattr(self._runner, "last_ui_dirty", False):
            new_spec = getattr(self._runner, "last_ui_spec", None)
            if isinstance(new_spec, dict):
                self._ui_spec = new_spec
            self._ui_dirty = True

    def get_ui_updates(self) -> Dict[str, Dict[str, Any]]:
        """Return the latest live ``set_ui_*`` widget mutation map from the worker."""
        return dict(self._ui_updates)

    def get_file_picker_staging_dir(self) -> Optional[Path]:
        """Return the worker-accessible isolated staging directory for ``ui.file_picker``."""
        sd = getattr(self._runner.policy, "scratch_dir", None)
        if sd is None:
            return None
        return Path(sd) / "picked"

    def consume_ui_dirty(self) -> bool:
        """Return True if the scene requested a structural UI rebuild, resetting the flag."""
        dirty = bool(self._ui_dirty)
        self._ui_dirty = False
        return dirty

    def apply_params(self, params: Dict[str, Any], rebuild: bool = True) -> Optional[MeshObject]:
        """
        Send a batch of parameter updates to the worker and optionally rebuild the 3D model.

        Args:
            params: Dictionary mapping parameter keys to values.
            rebuild: Whether to call ``construct_model()`` after applying the change.
        """
        new_params, new_model, is_anim = self._runner.set_params(
            params,
            rebuild=rebuild,
            progress_cb=self._progress_callback,
            existing_model=self.model,
        )
        self._params = new_params
        self.is_animated = is_anim
        self.last_update_was_delta = bool(getattr(self._runner, "last_was_delta", False))
        self._sync_runner_ui_delta()
        if new_model is not None:
            self.model = new_model
        return self.model

    def set_param(self, param_name: str, value: Any, trigger_callback: bool = True) -> MeshObject:
        """
        Update a single parameter in the sandboxed worker and rebuild the model.

        Args:
            param_name: Parameter attribute or control name to update.
            value: New parameter or control value.
            trigger_callback: Whether to invoke any legacy widget callback after setting the value.
        """
        res = self.apply_params({param_name: value}, rebuild=True)
        return res if res is not None else self.get_model()

    def invoke_action(self, action_key: str, *, rebuild: bool = True) -> Optional[MeshObject]:
        """
        Invoke a declarative UI button/action callback in the sandboxed worker.

        Args:
            action_key: Action/button key registered in ``SceneUI``.
            rebuild: Whether to call ``construct_model()`` after applying the change.
        """
        new_params, new_model, is_anim = self._runner.invoke_action(
            action_key,
            rebuild=rebuild,
            progress_cb=self._progress_callback,
            existing_model=self.model,
        )
        self._params = new_params
        self.is_animated = is_anim
        self.last_update_was_delta = bool(getattr(self._runner, "last_was_delta", False))
        self._sync_runner_ui_delta()
        if new_model is not None:
            self.model = new_model
        return new_model if not rebuild else self.model

    def get_model(self) -> MeshObject:
        """Return the current 3D model, rebuilding automatically for animated scenes."""
        if self.is_animated:
            return self.construct_model()
        if self.model is not None:
            return self.model
        return self.construct_model()

    def construct_model(self) -> MeshObject:
        """Request a 3D model update (incremental delta or full rebuild) from the sandboxed worker."""
        new_params, new_model, is_anim = self._runner.build_model(
            progress_cb=self._progress_callback,
            existing_model=self.model,
        )
        self._params = new_params
        self.is_animated = is_anim
        self.last_update_was_delta = bool(getattr(self._runner, "last_was_delta", False))
        self._sync_runner_ui_delta()
        if new_model is not None:
            self.model = new_model
        return self.model if self.model is not None else MeshObject(self.name)

    def cleanup_ui(self) -> None:
        """Release UI resources and shut down the underlying sandbox worker."""
        self.close()

    def close(self) -> None:
        """Terminate the underlying sandbox worker process and clean up temporary files."""
        if self._runner is not None:
            self._runner.close()


__all__ = ["SandboxSceneProxy"]
