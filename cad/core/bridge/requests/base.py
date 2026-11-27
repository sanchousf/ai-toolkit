"""
Base abstractions for CollabBridge HTTP REST request handlers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Tuple

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


@dataclass
class RequestContext:
    """Normalized HTTP request context passed to each BridgeRequest handler."""

    bridge: CollabBridge
    method: str
    path: str
    raw_path: str
    query: Dict[str, List[str]] = field(default_factory=dict)
    data: Dict[str, Any] = field(default_factory=dict)


class BridgeRequest(ABC):
    """Base class implemented by every CollabBridge HTTP REST endpoint handler."""

    method: ClassVar[str]
    paths: ClassVar[Tuple[str, ...]] = ()
    path_prefixes: ClassVar[Tuple[str, ...]] = ()

    @abstractmethod
    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        """Handle an HTTP request and return ``(status_code, json_payload)``."""
