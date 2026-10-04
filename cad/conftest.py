"""
Root pytest configuration for CAD package.
Ensures both the CAD package directory and its parent directory (workspace root) are in sys.path
so that tests can import both 'cad.<module>' and '<module>' seamlessly across CI and local environments.
"""

import sys
from pathlib import Path
try:
    import numpy
except ImportError:
    pass

cad_root = Path(__file__).resolve().parent
repo_root = cad_root.parent

for p in (cad_root, repo_root):
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

