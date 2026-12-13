"""Allow running `python -m cad.check ...` directly."""

from __future__ import annotations

import sys

from .runner import main

if __name__ == "__main__":
    sys.exit(main())
