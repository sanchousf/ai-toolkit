"""
CollabBridge HTTP request discovery and routing registry.

Every module in this package (except ``base`` and private ``_*`` modules) defines
a concrete :class:`BridgeRequest` subclass. ``get_request_router()`` discovers
all handlers automatically and routes ``(method, path)`` lookups with duplicate
route validation.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Type

from .base import BridgeRequest, RequestContext


@dataclass
class RequestRouter:
    """Maps normalized ``(HTTP_METHOD, path)`` pairs to BridgeRequest handlers."""

    exact: Dict[Tuple[str, str], BridgeRequest]
    prefixes: Dict[str, List[Tuple[str, BridgeRequest]]]

    def resolve(self, method: str, path: str) -> Optional[BridgeRequest]:
        """Resolve an HTTP method and normalized path to a registered handler."""
        method_key = method.upper()
        handler = self.exact.get((method_key, path))
        if handler is not None:
            return handler
        for prefix, pref_handler in self.prefixes.get(method_key, ()):
            if path.startswith(prefix):
                return pref_handler
        return None


_ROUTER_CACHE: Optional[RequestRouter] = None


def discover_request_classes() -> List[Type[BridgeRequest]]:
    """Discover all concrete BridgeRequest subclasses defined in this package."""
    classes: List[Type[BridgeRequest]] = []
    seen: set[Type[BridgeRequest]] = set()

    for module_info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if module_info.name.startswith("_") or module_info.name == "base":
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, BridgeRequest)
                and obj is not BridgeRequest
                and not inspect.isabstract(obj)
                and obj.__module__ == module.__name__
                and obj not in seen
            ):
                seen.add(obj)
                classes.append(obj)

    return classes


def build_request_router() -> RequestRouter:
    """Instantiate all discovered request handlers and construct a RequestRouter."""
    exact: Dict[Tuple[str, str], BridgeRequest] = {}
    prefixes_by_method: Dict[str, Dict[str, BridgeRequest]] = {}

    for req_cls in discover_request_classes():
        instance = req_cls()
        method_key = req_cls.method.upper()
        for path in req_cls.paths:
            route_key = (method_key, path)
            if route_key in exact:
                existing = type(exact[route_key]).__name__
                raise ValueError(
                    f"Duplicate bridge route {method_key} '{path}' "
                    f"registered by {req_cls.__name__} and {existing}"
                )
            exact[route_key] = instance

        method_prefixes = prefixes_by_method.setdefault(method_key, {})
        for prefix in req_cls.path_prefixes:
            if prefix in method_prefixes:
                existing = type(method_prefixes[prefix]).__name__
                raise ValueError(
                    f"Duplicate bridge route prefix {method_key} '{prefix}' "
                    f"registered by {req_cls.__name__} and {existing}"
                )
            method_prefixes[prefix] = instance

    sorted_prefixes: Dict[str, List[Tuple[str, BridgeRequest]]] = {
        m: sorted(pref_map.items(), key=lambda kv: len(kv[0]), reverse=True)
        for m, pref_map in prefixes_by_method.items()
    }
    return RequestRouter(exact=exact, prefixes=sorted_prefixes)


def get_request_router(refresh: bool = False) -> RequestRouter:
    """Return cached RequestRouter for all registered HTTP endpoints."""
    global _ROUTER_CACHE
    if _ROUTER_CACHE is None or refresh:
        _ROUTER_CACHE = build_request_router()
    return _ROUTER_CACHE


__all__ = [
    "BridgeRequest",
    "RequestContext",
    "RequestRouter",
    "discover_request_classes",
    "build_request_router",
    "get_request_router",
]
