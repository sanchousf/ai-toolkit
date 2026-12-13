"""Allow running `python -m cad.mcp_server` directly."""

from __future__ import annotations

from .server import main

if __name__ == "__main__":
    raise SystemExit(main())
