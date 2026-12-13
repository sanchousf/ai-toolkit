"""Allow running `python -m cad.save ...` directly."""

from __future__ import annotations

from .runner import main

if __name__ == "__main__":
    result = main()
    raise SystemExit(result if isinstance(result, int) else 0)
