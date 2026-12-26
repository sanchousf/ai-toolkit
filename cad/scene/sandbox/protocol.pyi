import numpy as np
from _typeshed import Incomplete
from cad.core.common.sandbox_config import DEFAULT_IPC_MAX_HEADER_BYTES as MAX_HEADER_BYTES, DEFAULT_IPC_MAX_PAYLOAD_BYTES as MAX_PAYLOAD_BYTES
from cad.core.geometry.object import MeshObject
from typing import Any, BinaryIO

__all__ = ['MAX_HEADER_BYTES', 'MAX_PAYLOAD_BYTES', 'ALLOWED_DTYPES', 'send_frame', 'recv_frame', 'serialize_model', 'deserialize_model']

ALLOWED_DTYPES: Incomplete

def send_frame(stream: BinaryIO, message: dict[str, Any], buffers: dict[str, np.ndarray] | None = None) -> None: ...
def recv_frame(stream: BinaryIO) -> tuple[dict[str, Any], dict[str, np.ndarray]]: ...
def serialize_model(model: MeshObject | None) -> tuple[dict[str, Any] | None, dict[str, np.ndarray]]: ...
def deserialize_model(tree: dict[str, Any] | None, buffers: dict[str, np.ndarray]) -> MeshObject | None: ...
