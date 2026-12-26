from .base import SandboxBackend, SandboxPolicy, SandboxedProcess
from pathlib import Path
from typing import Sequence

__all__ = ['LinuxBubblewrapBackend']

class LinuxBubblewrapBackend(SandboxBackend):
    name: str
    @classmethod
    def is_available(cls) -> bool: ...
    def spawn(self, cmd: Sequence[str], policy: SandboxPolicy, cwd: Path | None = None, env: dict[str, str] | None = None) -> SandboxedProcess: ...
