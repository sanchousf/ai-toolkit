#!/usr/bin/env python3
"""
scripts/probe_gl.py - Micro-probe to test whether OpenGL rasterization works
without triggering SIGILL (Illegal Instruction) under the current environment.
Exits 0 if OpenGL rasterization succeeds, non-zero otherwise.
"""
import sys

def probe() -> int:
    try:
        import glfw
        from OpenGL.GL import (
            glEnableClientState,
            glVertexPointer,
            glDrawArrays,
            GL_VERTEX_ARRAY,
            GL_FLOAT,
            GL_TRIANGLES,
        )
        import numpy as np

        if not glfw.init():
            return 1

        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        window = glfw.create_window(1, 1, "probe", None, None)
        if not window:
            return 1

        glfw.make_context_current(window)

        # Attempt vertex array setup & draw call (where llvmpipe SIGILL occurs on ARM64 PRoot)
        glEnableClientState(GL_VERTEX_ARRAY)
        dummy_verts = np.zeros(9, dtype=np.float32)
        glVertexPointer(3, GL_FLOAT, 0, dummy_verts)
        glDrawArrays(GL_TRIANGLES, 0, 3)

        glfw.destroy_window(window)
        return 0
    except Exception:
        return 1

if __name__ == "__main__":
    sys.exit(probe())
