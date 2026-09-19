from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
from .core.bridge import CollabBridge
from .core.rendering import PreviewRenderer, FlyingCamera
from .scene.base import BaseScene
from .scene.loader import SceneLoader

class SceneViewerApp:
    window_width: int
    window_height: int
    scenes_dir: Path
    scene_file: Optional[Path]
    debug: bool
    renderer: PreviewRenderer
    loader: SceneLoader
    active_scene: Optional[BaseScene]
    bridge: Optional[CollabBridge]
    def __init__(
        self,
        window_width: int = ...,
        window_height: int = ...,
        initial_scene: Optional[str] = ...,
        scenes_dir: Optional[Union[str, Path]] = ...,
        scene_file: Optional[Union[str, Path]] = ...,
        use_opengl: Optional[bool] = ...,
        start_bridge: bool = ...,
        bridge_port: Optional[int] = ...,
        config_dir: Optional[Union[str, Path]] = ...,
        config_file: Optional[Union[str, Path]] = ...,
        debug: bool = ...,
    ) -> None: ...
    def run(self) -> None: ...
    def update_stats_ui(self) -> None: ...

def main(argv: Optional[Sequence[str]] = ...) -> None: ...

__all__ = ["SceneViewerApp", "main"]

