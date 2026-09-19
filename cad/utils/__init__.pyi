"""
Backwards-compatibility shim for 'utils' package.
Forwards all legacy imports to the modular 'core' and 'scene' packages.
"""

try:
    from ..core.geometry import *
    from ..core.primitives import *
    from ..core.sdf import *
    from ..core.modeling import *
    from ..core.spatial import *
    from ..core.scratchpad import *
    from ..core.bridge import *
    from ..core.rendering import *
    from ..core.common import *
    from ..scene.base import BaseScene
except (ImportError, ValueError):
    from core.geometry import *
    from core.primitives import *
    from core.sdf import *
    from core.modeling import *
    from core.spatial import *
    from core.scratchpad import *
    from core.bridge import *
    from core.rendering import *
    from core.common import *
    from scene.base import BaseScene
