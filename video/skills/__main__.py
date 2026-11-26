"""Entry point for `python -m video.skills`."""

from __future__ import annotations

import sys

from video.skills.install import main

if __name__ == "__main__":
    sys.exit(main())
