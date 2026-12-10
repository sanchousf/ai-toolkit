"""Scene lifecycle mixins: loading, async progress, hot-reload watcher, and parameter tweaks."""

from __future__ import annotations

from .loader import SceneLoaderMixin
from .params import SceneParamsMixin
from .watcher import SceneWatcherMixin


class SceneLifecycleMixin(
    SceneLoaderMixin,
    SceneWatcherMixin,
    SceneParamsMixin,
):
    """Composite mixin managing scene discovery, loading, hot-reload, and parameter tweaks."""


__all__ = [
    "SceneLifecycleMixin",
    "SceneLoaderMixin",
    "SceneWatcherMixin",
    "SceneParamsMixin",
]
