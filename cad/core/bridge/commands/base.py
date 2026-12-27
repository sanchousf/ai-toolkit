"""
Base abstractions for CollabBridge CLI commands.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, Optional, Tuple


@dataclass
class CommandContext:
    """Execution context injected into each BridgeCommand."""

    port: int
    query_status_fn: Callable[[int], Dict[str, Any]]
    send_command_fn: Callable[..., Dict[str, Any]]
    query_object_fn: Callable[..., Dict[str, Any]]

    def query_status(self) -> Dict[str, Any]:
        """Fetch live status snapshot from the running CAD viewer."""
        return self.query_status_fn(self.port)

    def send_command(
        self,
        endpoint: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """POST a command payload to the running CAD viewer."""
        return self.send_command_fn(endpoint, payload, port=self.port)

    def query_object(self, name: str) -> Dict[str, Any]:
        """Fetch complete object details by name without altering selection."""
        return self.query_object_fn(name, port=self.port)

    def get_json(self, path: str, timeout: float = 60.0) -> Dict[str, Any]:
        """Send an HTTP GET request to a bridge endpoint and decode the JSON body."""
        from ..bridge import _client_headers

        url = f"http://127.0.0.1:{self.port}/{path.lstrip('/')}"
        req = urllib.request.Request(url, headers=_client_headers(self.port))
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


class BridgeCommand(ABC):
    """Base class implemented by every CollabBridge CLI command."""

    name: ClassVar[str]
    aliases: ClassVar[Tuple[str, ...]] = ()
    category: ClassVar[str] = "General"
    usage: ClassVar[str] = ""
    help: ClassVar[str] = ""

    @classmethod
    def all_names(cls) -> Tuple[str, ...]:
        """Return primary command name followed by all aliases."""
        return (cls.name, *cls.aliases)

    @classmethod
    def help_label(cls) -> str:
        """Return formatted label shown in CLI help text."""
        if cls.usage:
            return cls.usage
        return ", ".join(cls.all_names())

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        """
        Register CLI flags specific to this command on the given parser/registrar.

        Override in subclasses to declare command-specific optional flags via
        ``parser.add_argument(...)``. Shared flags across commands (e.g. ``--axis``,
        ``--clear``, ``--min-z``) are merged automatically by ``ArgumentRegistrar``
        as long as their argument definitions are compatible.
        """
        return None

    @abstractmethod
    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        """Execute this command using parsed CLI arguments and execution context."""
