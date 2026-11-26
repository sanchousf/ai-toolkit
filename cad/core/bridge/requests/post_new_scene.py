"""POST /scene/new — queue creating a new isolated in-memory scene."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class PostNewSceneRequest(BridgeRequest):
    method = "POST"
    paths = ("/scene/new", "/scene/create", "/new_scene")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        name = ctx.data.get("name") or "New In-Memory Scene"
        code_str = ctx.data.get("code")
        if not code_str:
            code_str = f'''from cad.scene import CadScene, BoxModel

class InMemScene(CadScene):
    name = "{name}"

    def __init__(self):
        super().__init__()
        self.box = BoxModel(30, 30, 20)
        self.box.name = "Box"
        self.box.color = (70, 160, 240, 255)
        self.model = self.construct_model()

    def construct_model(self):
        return self.box
'''
        reset_camera = bool(ctx.data.get("reset_camera", False))
        ctx.bridge.queue_action({
            "type": "load_scene_code",
            "code": code_str,
            "name": str(name),
            "reset_camera": reset_camera,
        })
        return HTTPStatus.OK, {
            "status": "queued",
            "action": "create_new_scene",
            "name": name,
        }
