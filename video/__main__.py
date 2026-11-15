"""Entry point for `python -m video`."""

from __future__ import annotations

import sys

from video.cli import main

if __name__ == "__main__":
    sys.exit(main())
