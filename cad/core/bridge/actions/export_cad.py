"""Export the active scene model to a CAD file on disk."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from .base import BridgeAction

if TYPE_CHECKING:
    from ..collab_bridge import CollabBridge


class ExportCadAction(BridgeAction):
    action_type = "export_cad"

    def execute(self, bridge: CollabBridge, action: Dict[str, Any]) -> None:
        fpath = action.get("file_path", "export.stl")
        fmt = action.get("format")
        model = self.get_active_model(bridge)
        if model is not None:
            from ...io import CADExporter

            out_path = CADExporter.export(model, fpath, file_format=fmt, ascii=action.get("ascii", False))
            print(f"[CollabBridge] Exported CAD file: {out_path}")
