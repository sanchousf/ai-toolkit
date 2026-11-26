"""GET /schema — return CAD primitive and operation introspection schemas."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Dict, Tuple

from .base import BridgeRequest, RequestContext


class GetSchemaRequest(BridgeRequest):
    method = "GET"
    paths = ("/schema", "/schemas")

    def handle(self, ctx: RequestContext) -> Tuple[HTTPStatus, Dict[str, Any]]:
        type_query = ctx.query.get("type", [None])[0]
        from ...introspection import (
            get_operations_schema,
            get_primitives_schema,
            get_schema_for_type,
        )

        if type_query:
            schema = get_schema_for_type(type_query)
            if schema is not None:
                return HTTPStatus.OK, {"status": "ok", "type": type_query, "schema": schema}
            return HTTPStatus.NOT_FOUND, {"status": "error", "error": f"Type '{type_query}' not found in schemas"}
        return HTTPStatus.OK, {
            "status": "ok",
            "primitives": get_primitives_schema(),
            "operations": get_operations_schema(),
        }
